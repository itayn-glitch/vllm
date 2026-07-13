# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma4 MTP (Multi-Token Prediction) speculator for speculative decoding.

The Gemma4 assistant model runs all decoder layers per draft step
(producing one token), and all its attention layers share KV cache
with the target model via cross-model KV sharing.
"""

from collections import defaultdict
from typing import Any

import torch
import torch.nn as nn

import vllm.envs as envs
from vllm.compilation.backends import set_model_tag
from vllm.config import VllmConfig, replace
from vllm.distributed.parallel_state import get_pp_group
from vllm.logger import init_logger
from vllm.model_executor.model_loader import get_model
from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
    AutoRegressiveSpeculator,
)

logger = init_logger(__name__)


class Gemma4Speculator(AutoRegressiveSpeculator):
    def __init__(self, vllm_config: VllmConfig, device):
        super().__init__(vllm_config, device)
        # Tree-MTP (VLLM_WONDERFUL_TREE_MTP, default OFF): fixed per-level
        # width tree rollout. Parents (row index of each node's parent) flow
        # out-of-band to the runner's verify step; a req-order snapshot guards
        # async reordering. See results/tree-mtp/DESIGN.md.
        self._tree_shape = None
        self.last_tree_parents: torch.Tensor | None = None
        self.tree_req_snapshot: list[str] | None = None
        if envs.VLLM_WONDERFUL_TREE_MTP:
            from vllm.v1.spec_decode.tree import TreeShape

            shape = TreeShape.from_str(envs.VLLM_WONDERFUL_TREE_MTP_WIDTHS)
            assert len(set(shape.widths)) == 1, (
                f"tree-MTP requires uniform per-level widths, got {shape.widths}"
            )
            assert shape.num_nodes == self.num_speculative_steps, (
                f"tree num_nodes ({shape.num_nodes}) must equal "
                f"num_speculative_tokens ({self.num_speculative_steps}); set "
                f"NUM_SPEC={shape.num_nodes}"
            )
            self._tree_shape = shape
            logger.info(
                "Gemma4 tree-MTP enabled: widths=%s (%d nodes, %d rows)",
                shape.widths,
                shape.num_nodes,
                shape.num_rows,
            )

    @property
    def advance_draft_positions(self) -> bool:
        # Gemma4 MTP is Q-only and reads K/V from the target's existing cache.
        # No new KV slots are written, so positions and seq_lens stay fixed.
        return False

    def propose(self, *args, **kwargs) -> torch.Tensor:
        dummy_run = kwargs.get("dummy_run", False)
        if self._tree_shape is None or dummy_run:
            self.last_tree_parents = None
            return super().propose(*args, **kwargs)
        return self._propose_tree(*args, **kwargs)

    @torch.inference_mode()
    def _propose_tree(
        self,
        input_batch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states,
        num_sampled,
        num_rejected,
        last_sampled,
        next_prefill_tokens,
        temperature,
        seeds,
        num_tokens_across_dp=None,
        dummy_run: bool = False,
        skip_attn_for_dummy_run: bool = False,
        mm_inputs=None,
        is_profile: bool = False,
    ) -> torch.Tensor:
        """Eager fixed-per-level-width tree rollout (widths W, D levels).

        Reuses the base prefill to obtain the drafter feedback hidden per
        request (level-0 parent hidden). Because the drafter is Q-only,
        KV-shared and constant-position, every frontier node attends to the
        same frozen target KV at the same position, so nodes are independent
        and each level runs W separate num_reqs-shaped draft forwards — no
        W-row metadata expansion. Produces draft_tokens[:num_reqs, num_nodes]
        (level-major) and records parent ROW indices in self.last_tree_parents.
        """
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
        from vllm.v1.worker.gpu.spec_decode.autoregressive.speculator import (
            prepare_prefill_inputs,
        )

        shape = self._tree_shape
        assert shape is not None
        W = shape.widths[0]
        num_reqs = input_batch.num_reqs
        dev = self.hidden_states.device

        # --- base prefill: draft forward over target tokens -> per-req hidden ---
        hidden_states = last_hidden_states
        self.hidden_states[: input_batch.num_tokens_after_padding].copy_(hidden_states)
        self._copy_request_inputs(
            num_reqs, input_batch.idx_mapping, temperature, seeds
        )
        prepare_prefill_inputs(
            self.last_token_indices,
            self.current_draft_step,
            self.input_buffers,
            input_batch,
            num_sampled,
            num_rejected,
            last_sampled,
            next_prefill_tokens,
            self.max_num_reqs,
        )
        last_tok_idx = self.last_token_indices[:num_reqs]
        base_positions = self.input_buffers.positions[last_tok_idx].clone()
        self.current_draft_step.fill_(0)
        last_hidden, feedback_hidden = self._run_model(
            input_batch.num_tokens,
            attn_metadata,
            slot_mappings,
            num_tokens_across_dp=None,
            cudagraph_runtime_mode=CUDAGraphMode.NONE,
        )
        root_hidden = last_hidden[last_tok_idx]  # [num_reqs, H] for top-W logits
        fb = (
            feedback_hidden[last_tok_idx]
            if feedback_hidden is not last_hidden
            else root_hidden
        )
        self.input_buffers.positions[:num_reqs] = base_positions

        # --- level 0: top-W children of the root ---
        # Feedback hidden (fed to the next draft step) has self.hidden_size,
        # which differs from the draft logits hidden (root_hidden.shape[-1]).
        H = self.hidden_states.shape[-1]
        cum = torch.empty(num_reqs, W, device=dev)  # cumulative logprob
        node_tokens = torch.empty(
            num_reqs, shape.num_nodes, dtype=torch.int64, device=dev
        )
        parents = torch.zeros(
            num_reqs, shape.num_nodes, dtype=torch.int32, device=dev
        )
        frontier_hidden = torch.empty(num_reqs, W, H, device=dev, dtype=fb.dtype)

        lp0 = torch.log_softmax(
            self.model.compute_logits(root_hidden).float(), dim=-1
        )
        v0, t0 = torch.topk(lp0, W, dim=-1)
        node_tokens[:, 0:W] = t0
        cum[:] = v0
        # every level-0 node's feedback-hidden is the shared root feedback
        frontier_hidden[:] = fb.unsqueeze(1)
        frontier_tokens = t0  # [num_reqs, W]

        # decode-step layout: 1 token/req. Set query_start_loc = arange and
        # constant draft positions before building the decode metadata.
        self.input_buffers.positions[:num_reqs] = base_positions
        qsl = torch.arange(num_reqs + 1, dtype=torch.int32, device=dev)
        self.input_buffers.query_start_loc[: num_reqs + 1] = qsl
        # decode-step attn metadata (constant positions -> build once)
        slot_maps = self.block_tables.compute_slot_mappings(
            self.idx_mapping[:num_reqs],
            self.input_buffers.query_start_loc[: num_reqs + 1],
            self.input_buffers.positions[:num_reqs],
            num_reqs,
        )
        smbl = build_slot_mappings_by_layer(slot_maps, self.kv_cache_config)
        dec_md = self._build_draft_attn_metadata(
            num_reqs=num_reqs, num_reqs_padded=num_reqs, num_tokens_padded=num_reqs
        )

        child_k = 16
        for level in range(1, shape.num_levels):
            # node_tokens/parents are NODE-indexed (0-based); level l's nodes
            # begin at node column = level_row_start[level] - 1 (the -1 drops
            # the root row). Parent VALUES stay ROW-indexed (see below).
            node0 = shape.level_row_start[level] - 1
            cand_lp = torch.empty(num_reqs, W, child_k, device=dev)
            cand_tok = torch.empty(
                num_reqs, W, child_k, dtype=torch.int64, device=dev
            )
            cand_hidden = torch.empty(num_reqs, W, H, device=dev, dtype=fb.dtype)
            for w in range(W):
                self.input_buffers.input_ids[:num_reqs] = frontier_tokens[
                    :, w
                ].int()
                self.hidden_states[:num_reqs] = frontier_hidden[:, w]
                lh, fbh = self._run_model(
                    num_reqs, dec_md, smbl, None, CUDAGraphMode.NONE
                )
                lp = torch.log_softmax(
                    self.model.compute_logits(lh[:num_reqs]).float(), dim=-1
                )
                cw, tw = torch.topk(lp, child_k, dim=-1)
                cand_lp[:, w] = cum[:, w : w + 1] + cw
                cand_tok[:, w] = tw
                cand_hidden[:, w] = (
                    fbh[:num_reqs] if fbh is not lh else lh[:num_reqs]
                )
            flat_lp = cand_lp.reshape(num_reqs, W * child_k)
            cum, sel = torch.topk(flat_lp, W, dim=-1)  # [num_reqs, W]
            parent_w = sel // child_k  # which frontier slot
            child_i = sel % child_k
            tokens = cand_tok.reshape(num_reqs, W * child_k).gather(1, sel)
            node_tokens[:, node0 : node0 + W] = tokens
            # parent ROW index = previous level's first ROW + parent_w
            parents[:, node0 : node0 + W] = (
                shape.level_row_start[level - 1] + parent_w
            ).to(torch.int32)
            frontier_tokens = tokens
            frontier_hidden = cand_hidden.gather(
                1, parent_w.unsqueeze(-1).expand(num_reqs, W, H)
            )

        self.draft_tokens[:num_reqs, : shape.num_nodes] = node_tokens
        self.last_tree_parents = parents
        self.tree_req_snapshot = list(input_batch.req_ids[:num_reqs])
        return self.draft_tokens[:num_reqs]

    def load_draft_model(
        self,
        target_model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> nn.Module:
        draft_vllm_config = self._create_draft_vllm_config()
        with set_model_tag("eagle_head"):
            draft_model = get_model(
                vllm_config=draft_vllm_config,
                model_config=self.speculative_config.draft_model_config,
                load_config=self.speculative_config.draft_load_config,
            )
        self._setup_gemma4_kv_sharing(draft_model, target_attn_layer_names)
        self._share_embeddings(draft_model, target_model)
        return draft_model

    def _create_draft_vllm_config(self) -> VllmConfig:
        """Preserve the target's forced TRITON_ATTN backend for draft layers.

        Gemma4 forces TRITON_ATTN due to heterogeneous head dimensions
        (head_dim=256 sliding, global_head_dim=512 full). The base class
        resets attention_config.backend to None for draft models, causing
        sliding layers to fall back to FLASH_ATTN which cannot handle
        KV-shared cache. Override to carry the target's backend through.
        """
        draft_model_config = self.speculative_config.draft_model_config
        draft_vllm_config = replace(
            self.vllm_config,
            model_config=draft_model_config,
        )
        target_backend = self.vllm_config.attention_config.backend
        if target_backend is not None:
            draft_vllm_config = replace(
                draft_vllm_config,
                attention_config=replace(
                    draft_vllm_config.attention_config,
                    backend=target_backend,
                ),
            )
        return draft_vllm_config

    def _setup_gemma4_kv_sharing(
        self,
        model: nn.Module,
        target_attn_layer_names: set[str],
    ) -> None:
        """Wire draft layers to share KV with the target model.

        Each draft decoder layer is mapped to the last non-KV-shared
        target layer of the same attention type (sliding or full).
        """
        draft_config = self.speculative_config.draft_model_config.hf_config
        draft_text_config = draft_config.get_text_config()
        target_config = self.vllm_config.model_config.hf_config
        target_text_config = target_config.get_text_config()
        target_layer_types = getattr(target_text_config, "layer_types", [])

        if not (hasattr(model, "model") and hasattr(model.model, "layers")):
            return

        target_num_kv_shared = getattr(target_text_config, "num_kv_shared_layers", 0)
        num_non_shared = len(target_layer_types) - target_num_kv_shared
        type_to_target_indices: dict[str, list[int]] = defaultdict(list)
        for idx, lt in enumerate(target_layer_types[:num_non_shared]):
            type_to_target_indices[lt].append(idx)

        target_prefix = "model.layers"
        for name in target_attn_layer_names:
            if ".layers." in name:
                target_prefix = name.split(".layers.")[0] + ".layers"
                break

        draft_layer_types = getattr(draft_text_config, "layer_types", [])
        for draft_idx, layer in enumerate(model.model.layers):
            if not hasattr(layer, "self_attn"):
                continue
            attn = getattr(layer.self_attn, "attn", None)
            if attn is None:
                continue

            draft_layer_type = (
                draft_layer_types[draft_idx]
                if draft_idx < len(draft_layer_types)
                else "full_attention"
            )
            candidates = type_to_target_indices.get(draft_layer_type, [])
            if not candidates:
                logger.warning(
                    "No target layer of type '%s' for draft layer %d",
                    draft_layer_type,
                    draft_idx,
                )
                continue

            target_idx = candidates[-1]
            target_layer_name = f"{target_prefix}.{target_idx}.self_attn.attn"
            attn.kv_sharing_target_layer_name = target_layer_name
            logger.info(
                "Gemma4 MTP: draft layer %d (%s) -> %s",
                draft_idx,
                draft_layer_type,
                target_layer_name,
            )

    def _share_embeddings(
        self,
        draft_model: nn.Module,
        target_model: nn.Module,
    ) -> None:
        target_language_model = (
            target_model.get_language_model()
            if hasattr(target_model, "get_language_model")
            else target_model
        )
        if get_pp_group().world_size == 1:
            target_embed = getattr(target_language_model.model, "embed_tokens", None)
            if target_embed is not None:
                del draft_model.model.embed_tokens
                draft_model.model.embed_tokens = target_embed
