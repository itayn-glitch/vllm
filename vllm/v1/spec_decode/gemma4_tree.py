# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tree speculative decoding (tree-MTP) runner-side helpers for Gemma4 MTP.

Shallow-wide tree with a FIXED per-level width (default [6,6,6,6] = 24 nodes +
1 root row = 25 query rows/seq) and STRICT lossless acceptance. Env-gated by
``VLLM_WONDERFUL_TREE_MTP`` (default OFF). Design: results/tree-mtp/DESIGN.md.

Verify-row layout is level-major: row 0 = root (last accepted token), rows
1..W1 = level-0 nodes, etc. KV slots stay ROW-indexed (the standard chain
slot_mapping), only the RoPE positions are remapped to base_pos + depth(row).
Attention causality in the unified kernel is row-index based, so ancestors
(always earlier rows) are reachable and the per-seq ``qq_bias`` buffer masks
non-ancestor earlier rows.

Safety property this module relies on: strict chain rejection is lossless for
ARBITRARY draft tokens, so any step that does not meet the tree preconditions
falls back to plain chain verify (no qq_bias, arange positions) and remains
byte-correct — only acceptance length suffers.
"""

from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.v1.spec_decode.tree import TreeShape, build_qq_bias, tree_greedy_accept

logger = init_logger(__name__)

PLACEHOLDER_TOKEN_ID = -1


@dataclass
class TreeVerifyState:
    """Per-step state captured before the target forward of a tree verify."""

    shape: TreeShape
    # [B, num_nodes] int32 parent ROW index per node (row k+1's parent).
    parents: torch.Tensor
    # [B] int64: first flattened token row of each sequence (query_start_loc).
    row_starts: torch.Tensor
    # [(kv_cache, slot_mapping)] pairs for the accepted-path KV slot copy.
    kv_copy_pairs: list[tuple[torch.Tensor, torch.Tensor]]
    # [B, num_nodes] drafted token per node (row k+1). Set by the verify hook.
    node_tokens: torch.Tensor | None = None
    # Filled by tree_accept(): [B] int32 deepest accepted ROW per seq.
    deepest_rows: torch.Tensor | None = None


def is_uniform_tree_step(
    spec_decode_metadata,
    num_reqs: int,
    shape: TreeShape,
    sampling_metadata,
    tree_parents: torch.Tensor | None,
) -> bool:
    """True iff this verify step can run in tree mode: pure uniform decode
    (every request scheduled exactly num_nodes drafts), all-greedy sampling,
    and the proposer stored tree parents for this batch."""
    if spec_decode_metadata is None or tree_parents is None:
        return False
    if tree_parents.shape[0] != num_reqs:
        return False
    if not getattr(sampling_metadata, "all_greedy", False):
        return False
    nd = spec_decode_metadata.num_draft_tokens
    return len(nd) == num_reqs and all(n == shape.num_nodes for n in nd)


def remap_tree_positions(
    positions: torch.Tensor,
    row_starts: torch.Tensor,
    shape: TreeShape,
) -> None:
    """Overwrite RoPE positions for the verify rows in-place:
    positions[row_start + i] = positions[row_start] + depth(i).
    Must run AFTER slot mappings are computed (slots stay row-indexed)."""
    depths = shape.depths.to(positions.device)
    idx = row_starts[:, None] + torch.arange(
        shape.num_rows, device=positions.device, dtype=row_starts.dtype
    )
    base = positions[row_starts]
    positions[idx.reshape(-1)] = (base[:, None] + depths[None, :]).reshape(-1)


def build_tree_bias(
    state: TreeVerifyState,
    dtype: torch.dtype,
    device: torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-seq qq_bias buffer, laid out (B*num_rows, num_rows) so the kernel
    can index rows by GLOBAL query row (qq_bias_per_seq=True). If ``out`` is
    given, writes in-place (stable pointer for cuda-graph replay)."""
    return build_qq_bias(state.parents, state.shape, dtype, device, out=out)


def tree_accept(
    state: TreeVerifyState,
    logits: torch.Tensor,
    node_tokens: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Strict greedy tree acceptance over the verify logits.

    logits: [B*num_rows, V] — target logits at every verify row, per-seq
        contiguous (spec_decode_metadata.logits_indices ordering).
    node_tokens: [B, num_nodes] — the drafted node tokens (row k+1).
    Returns (sampled_token_ids [B, num_nodes+1] with PLACEHOLDER padding,
             accepted_len [B] int32). Also performs the accepted-path KV
    slot copy and records deepest rows for the next drafting step.
    """
    shape = state.shape
    B = node_tokens.shape[0]
    argmax_rows = logits.view(B, shape.num_rows, -1).argmax(dim=-1)
    accepted_len, path_rows, emitted = tree_greedy_accept(
        argmax_rows, node_tokens, state.parents, shape
    )

    # Pad emitted [B, num_levels+1] out to [B, num_nodes+1] to match the
    # chain rejection-sampler output shape the bookkeeping expects.
    out = torch.full(
        (B, shape.num_nodes + 1),
        PLACEHOLDER_TOKEN_ID,
        dtype=torch.int64,
        device=emitted.device,
    )
    out[:, : emitted.shape[1]] = emitted

    # Deepest accepted row per seq (0 = root when nothing accepted).
    lvl_idx = (accepted_len - 1).clamp_(min=0)
    deepest = torch.where(
        accepted_len > 0,
        path_rows.gather(1, lvl_idx.long().unsqueeze(1)).squeeze(1),
        torch.zeros_like(accepted_len),
    )
    state.deepest_rows = deepest.to(torch.int32)

    _copy_accepted_path_kv(state, path_rows, accepted_len)
    return out, accepted_len


def _copy_accepted_path_kv(
    state: TreeVerifyState,
    path_rows: torch.Tensor,
    accepted_len: torch.Tensor,
) -> None:
    """Move accepted-path KV to the canonical (chain-order) slots.

    The verify pass wrote node KV at ROW-indexed slots; future steps read the
    token at position p+1+l from the slot the chain layout assigned to row
    l+1. For every accepted level l: slot[row l+1] <- slot[path_rows[l]].
    Rows where path == l+1 already are skipped implicitly (self-copy is
    harmless and cheap; we filter for clarity)."""
    shape = state.shape
    B, L = path_rows.shape
    lvl = torch.arange(L, device=path_rows.device, dtype=torch.int32)
    valid = lvl[None, :] < accepted_len[:, None]  # [B, L]
    src_rows = torch.where(valid, path_rows, torch.ones_like(path_rows))
    dst_rows = (lvl + 1)[None, :].expand(B, L)
    need = valid & (src_rows != dst_rows)
    if not torch.any(need):
        # Cheap fast-path check; a single small D2H sync per step in eager
        # mode. Acceptable for the M2 correctness prototype.
        return
    flat_src = (state.row_starts[:, None] + src_rows)[need]
    flat_dst = (state.row_starts[:, None] + dst_rows)[need]
    for kv_cache, slot_mapping in state.kv_copy_pairs:
        # kv_cache: (num_blocks, 2, block_size, H, D); slots index
        # (num_blocks * block_size) after moving block_size next to blocks.
        src_slots = slot_mapping[flat_src].long()
        dst_slots = slot_mapping[flat_dst].long()
        nb, two, bs = kv_cache.shape[0], kv_cache.shape[1], kv_cache.shape[2]
        kv_cache[dst_slots // bs, :, dst_slots % bs] = kv_cache[
            src_slots // bs, :, src_slots % bs
        ]


def tree_token_indices_to_sample(
    state: TreeVerifyState,
) -> torch.Tensor:
    """Flattened row index of the deepest accepted row per seq — replaces the
    chain formula (which assumes the path is the first accepted_len rows)."""
    assert state.deepest_rows is not None, "tree_accept must run first"
    return (state.row_starts + state.deepest_rows.long()).to(torch.int32)
