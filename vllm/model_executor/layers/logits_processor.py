# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""A layer that compute logits from hidden_stats."""

import contextlib
import os
import threading

import torch

from vllm.distributed import (
    get_tensor_model_parallel_world_size,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_gather,
)
from vllm.model_executor.custom_op import PluggableLayer
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.platforms import current_platform

# --- Wonderful: greedy verify softcap skip (optimization #3) ---------------
# For pure-greedy decode, argmax(softcap(x)) == argmax(x) because Gemma's
# final-logit softcap  c*tanh(x/c)  is strictly increasing (monotonic). So the
# full-vocab tanh over ~262k logits per step is wasted work before argmax.
# When VLLM_WONDERFUL_GREEDY_SKIP_SOFTCAP=1 (default OFF) AND the current step
# is provably greedy for every request (set via `greedy_skip_softcap(...)` from
# the sampler-aware call site), we skip the tanh. Sampled (temp>0) requests are
# never affected: the context flag is only enabled for greedy-eligible steps.
_GREEDY_SKIP_SOFTCAP = os.getenv("VLLM_WONDERFUL_GREEDY_SKIP_SOFTCAP", "0") == "1"
_skip_softcap_state = threading.local()

# --- Wonderful: block16 fused lm_head-argmax (optimization #2) --------------
# When VLLM_WONDERFUL_FUSED_ARGMAX=1, argmax-only call sites (get_top_tokens)
# fuse the lm_head GEMM epilogue with a running argmax so the full
# [num_logits, vocab] logits are never written to HBM. Fail-closed to the
# materialize-then-argmax path when preconditions are unmet.
_FUSED_ARGMAX = os.getenv("VLLM_WONDERFUL_FUSED_ARGMAX", "0") == "1"


def _should_skip_softcap() -> bool:
    """True iff the env flag is set and the enclosing step opted in."""
    return _GREEDY_SKIP_SOFTCAP and getattr(_skip_softcap_state, "skip", False)


@contextlib.contextmanager
def greedy_skip_softcap(enabled: bool):
    """Mark the enclosed logits computation as greedy softcap-skippable.

    A no-op unless VLLM_WONDERFUL_GREEDY_SKIP_SOFTCAP=1. The caller must pass
    `enabled=True` only when every request in the step is greedy with no
    logprobs (i.e. the softcap cannot change any observable output).
    """
    prev = getattr(_skip_softcap_state, "skip", False)
    _skip_softcap_state.skip = bool(enabled) and _GREEDY_SKIP_SOFTCAP
    try:
        yield
    finally:
        _skip_softcap_state.skip = prev


# --8<-- [start:logits_processor]
@PluggableLayer.register("logits_processor")
class LogitsProcessor(PluggableLayer):
    """Process logits and apply logits processors from sampling metadata.

    This layer does the following:
    1. Gather logits from model hidden_states.
    2. Scale logits if needed.
    3. Apply logits processors (if any).
    """

    # --8<-- [end:logits_processor]

    def __init__(
        self,
        vocab_size: int,
        org_vocab_size: int | None = None,
        scale: float = 1.0,
        logits_as_input: bool = False,
        soft_cap: float | None = None,
    ) -> None:
        """
        Args:
            scale: A scaling factor to apply to the logits.
        """
        super().__init__()
        self.scale = scale
        self.vocab_size = vocab_size
        # Whether the input is logits (default is hidden states).
        self.logits_as_input = logits_as_input
        # original vocabulary size (without LoRA).
        self.org_vocab_size = org_vocab_size or vocab_size
        # Soft cap the logits. Used in Gemma 2.
        self.soft_cap = soft_cap
        # Whether to use gather or all-gather to gather the logits.
        self.use_all_gather = current_platform.use_all_gather()

    def forward(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        if self.logits_as_input:
            logits = hidden_states
        else:
            # Get the logits for the next tokens.
            logits = self._get_logits(hidden_states, lm_head, embedding_bias)
        if logits is not None:
            # Skip the full-vocab tanh softcap on the greedy verify path:
            # argmax is invariant under the strictly-increasing softcap, so for
            # a provably-greedy step (no logprobs) this elementwise pass over
            # [num_logits, vocab] is wasted work. Gated by env flag + context.
            if self.soft_cap is not None and not _should_skip_softcap():
                logits = logits / self.soft_cap
                logits = torch.tanh(logits)
                logits = logits * self.soft_cap

            if self.scale != 1.0:
                logits *= self.scale
        return logits

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """gather/all-gather the logits tensor across model parallel group."""
        if self.use_all_gather:
            # Gather is not supported for some devices such as TPUs.
            # Use all-gather instead.
            # NOTE(woosuk): Here, the outputs of every device should not be None
            # because XLA requires strict SPMD among all devices. Every device
            # should execute the same operations after gathering the logits.
            logits = tensor_model_parallel_all_gather(logits)
        else:
            # None may be returned for rank > 0
            logits = tensor_model_parallel_gather(logits)
        return logits

    def _get_logits(
        self,
        hidden_states: torch.Tensor,
        lm_head: VocabParallelEmbedding,
        embedding_bias: torch.Tensor | None,
    ) -> torch.Tensor | None:
        # Get the logits for the next tokens.
        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)

        # Gather logits for TP
        logits = self._gather_logits(logits)

        # Remove paddings in vocab (if any).
        if logits is not None:
            logits = logits[..., : self.org_vocab_size]
        return logits

    def _maybe_fused_argmax(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None,
        tp_size: int,
    ) -> torch.Tensor | None:
        """Fused lm_head-argmax fast path (block16). Returns argmax ids [M] or
        None to fall through to the materialize-then-argmax path (fail-closed).
        """
        # Preconditions: single TP shard, no bias, positive scale, no vocab
        # padding, and a dense (unquantized) weight the kernel can read directly.
        if tp_size != 1 or embedding_bias is not None:
            return None
        if self.scale <= 0.0:
            return None
        if getattr(lm_head, "shard_indices", None) is not None:
            if lm_head.shard_indices.num_org_vocab_padding > 0:
                return None
        weight = getattr(lm_head, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.dtype not in (
            torch.bfloat16,
            torch.float16,
            torch.float32,
        ):
            # Quantized (int4/Marlin) lm_head: the dense-weight kernel does not
            # apply here. The int4 dequant epilogue is a documented follow-up.
            return None
        try:
            from vllm.model_executor.layers.fused_lm_head_argmax import (
                fused_lm_head_argmax,
            )

            argmax_ids, _ = fused_lm_head_argmax(
                hidden_states, weight, scale=float(self.scale)
            )
            return argmax_ids.to(torch.int64)
        except Exception:
            # Any kernel/shape failure -> fall through to the exact path.
            return None

    def get_top_tokens(
        self,
        lm_head: VocabParallelEmbedding,
        hidden_states: torch.Tensor,
        embedding_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Vocab-parallel argmax without all-gathering full logits.

        Each TP rank computes local argmax, then only the (value, index) pairs
        are gathered and reduced. Communication: O(batch * 2 * tp_size) vs
        O(batch * vocab_size).
        """
        if self.scale <= 0.0 and self.scale != 1.0:
            raise ValueError(
                "The local argmax reduction optimization is not supported for "
                "non-positive logit scaling factors."
            )
        tp_size = get_tensor_model_parallel_world_size()

        # Wonderful block16: fuse the lm_head GEMM with a running argmax so the
        # full [M, vocab] logits are never materialized in HBM. Fail-closed: only
        # for TP==1, a dense (unquantized) lm_head, no bias, positive scale, and
        # no vocab padding. The fused argmax is softcap-invariant, so it composes
        # with VLLM_WONDERFUL_GREEDY_SKIP_SOFTCAP by construction (never applies
        # the softcap). Any unmet precondition falls through to the path below.
        if _FUSED_ARGMAX:
            fused = self._maybe_fused_argmax(
                lm_head, hidden_states, embedding_bias, tp_size
            )
            if fused is not None:
                return fused

        logits = lm_head.quant_method.apply(lm_head, hidden_states, bias=embedding_bias)
        # This path only ever returns argmax token ids, so the monotonic
        # softcap can never change the result; skip it when opted in.
        if self.soft_cap is not None and not _GREEDY_SKIP_SOFTCAP:
            logits = torch.tanh(logits / self.soft_cap) * self.soft_cap
        if self.scale != 1.0:
            logits = logits * self.scale

        # Mask out padding entries beyond org_vocab_size on this shard.
        num_pad = lm_head.shard_indices.num_org_vocab_padding
        if num_pad > 0:
            logits[..., -num_pad:] = -float("inf")

        local_max_vals, local_max_indices = logits.max(dim=-1)

        # Convert shard-local indices to global vocab indices.
        vocab_start = lm_head.shard_indices.org_vocab_start_index
        global_indices = local_max_indices + vocab_start

        if tp_size == 1:
            return global_indices

        # All-gather (value, index) pairs, then reduce to global argmax.
        # Use float32 to avoid bf16 precision loss on large vocab indices.
        local_pair = torch.stack(
            [local_max_vals.float(), global_indices.float()], dim=-1
        )
        # [batch, 2] -> [batch, 2 * tp_size]
        gathered = tensor_model_parallel_all_gather(local_pair, dim=-1)
        # [batch, tp_size, 2] where [:, :, 0]=values, [:, :, 1]=indices
        gathered = gathered.view(hidden_states.shape[0], tp_size, 2)
        max_rank_idx = gathered[:, :, 0].argmax(dim=-1, keepdim=True)
        top_tokens = gathered[:, :, 1].gather(dim=-1, index=max_rank_idx)
        return top_tokens.squeeze(-1).to(torch.int64)

    def extra_repr(self) -> str:
        s = f"vocab_size={self.vocab_size}"
        s += f", org_vocab_size={self.org_vocab_size}"
        s += f", scale={self.scale}, logits_as_input={self.logits_as_input}"
        return s
