# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shallow-wide tree speculative decoding primitives (pure torch).

Row layout is level-major: row 0 is the root (the last accepted token),
rows 1..W1 are level-0 nodes, then W2 level-1 nodes, etc. Node ``k``
(0-based over all nodes) occupies row ``k + 1``.
"""

import torch


class TreeShape:
    """Fixed per-level-width speculative tree.

    ``depth(row 0) = 0`` and ``depth(level-l node) = l + 1``, so
    ``position_offsets`` (RoPE position of row i relative to the base
    position) equals ``depths``.
    """

    def __init__(self, widths: list[int]):
        assert len(widths) > 0 and all(w > 0 for w in widths), (
            f"widths must be non-empty positive ints, got {widths}"
        )
        self.widths = list(widths)
        self.num_levels = len(self.widths)
        self.num_nodes = sum(self.widths)
        self.num_rows = self.num_nodes + 1
        depths = [0]
        self.level_row_start: list[int] = []
        row = 1
        for level, width in enumerate(self.widths):
            self.level_row_start.append(row)
            depths.extend([level + 1] * width)
            row += width
        self.depths = torch.tensor(depths, dtype=torch.int32)
        self.position_offsets = self.depths

    @classmethod
    def from_str(cls, s: str) -> "TreeShape":
        return cls([int(part) for part in s.split(",")])


def build_qq_bias(
    parents: torch.Tensor,
    shape: TreeShape,
    dtype: torch.dtype,
    device: torch.device,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Per-sequence tree attention bias.

    Args:
        parents: [B, num_nodes] int; ``parents[b, k]`` is the ROW index
            (0..num_rows-1) of node k's parent (level-0 nodes have parent 0).
        shape: the tree shape (node k occupies row k + 1).
        dtype: output dtype.
        device: output device.

    Returns:
        [B * num_rows, num_rows] bias: 0.0 where key-row j is an
        ancestor-or-self of query-row i (within the same sequence),
        -inf otherwise. The root row sees only itself.
    """
    assert shape.num_rows <= 63, "bitmask ancestor encoding needs num_rows <= 63"
    B = parents.shape[0]
    parents = parents.to(device=device, dtype=torch.int64)
    num_rows = shape.num_rows

    # Per-row ancestor-or-self bitmask; bit j of mask[b, i] means row j is an
    # ancestor of row i (or i itself). Level l parents always point to rows of
    # level l-1 (already computed), so fill level by level.
    mask = torch.zeros(B, num_rows, dtype=torch.int64, device=device)
    mask[:, 0] = 1
    for level in range(shape.num_levels):
        start = shape.level_row_start[level]
        width = shape.widths[level]
        rows = torch.arange(start, start + width, device=device)
        parent_rows = parents[:, start - 1 : start - 1 + width]  # [B, width]
        parent_masks = torch.gather(mask, 1, parent_rows)
        mask[:, start : start + width] = parent_masks | (1 << rows)[None, :]

    bits = torch.arange(num_rows, device=device)
    visible = ((mask[:, :, None] >> bits[None, None, :]) & 1).bool()
    bias = torch.where(
        visible,
        torch.zeros((), dtype=dtype, device=device),
        torch.full((), float("-inf"), dtype=dtype, device=device),
    ).reshape(B * num_rows, num_rows)
    if out is not None:
        # In-place into a persistent buffer so a captured cuda graph replays
        # against a stable pointer (contents rewritten each verify step).
        out[: B * num_rows].copy_(bias)
        return out[: B * num_rows]
    return bias


def tree_greedy_accept(
    argmax_rows: torch.Tensor,
    node_tokens: torch.Tensor,
    parents: torch.Tensor,
    shape: TreeShape,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Strict greedy (temp-0) tree acceptance.

    Args:
        argmax_rows: [B, num_rows] int; target argmax token at every row.
        node_tokens: [B, num_nodes] int; the drafted token in each node
            (node k occupies row k + 1).
        parents: [B, num_nodes] int; parent ROW index of each node.
        shape: the tree shape.

    Returns:
        accepted_len: [B] int32, number of accepted nodes (0..num_levels).
        path_rows: [B, num_levels] int32, accepted row index per level,
            -1 padded.
        emitted: [B, num_levels + 1] int64, the emitted tokens; positions
            beyond ``accepted_len`` (the bonus slot) are -1. Matches exactly
            what non-speculative greedy would emit.
    """
    B = argmax_rows.shape[0]
    device = argmax_rows.device
    num_levels = shape.num_levels
    argmax_rows = argmax_rows.to(torch.int64)
    node_tokens = node_tokens.to(torch.int64)
    parents = parents.to(torch.int64)

    accepted_len = torch.zeros(B, dtype=torch.int32, device=device)
    path_rows = torch.full((B, num_levels), -1, dtype=torch.int32, device=device)
    emitted = torch.full((B, num_levels + 1), -1, dtype=torch.int64, device=device)

    cur_row = torch.zeros(B, dtype=torch.int64, device=device)
    alive = torch.ones(B, dtype=torch.bool, device=device)
    for level in range(num_levels):
        start = shape.level_row_start[level]
        width = shape.widths[level]
        level_parents = parents[:, start - 1 : start - 1 + width]  # [B, width]
        level_tokens = node_tokens[:, start - 1 : start - 1 + width]  # [B, width]
        target = torch.gather(argmax_rows, 1, cur_row[:, None])  # [B, 1]
        match = (
            (level_parents == cur_row[:, None])
            & (level_tokens == target)
            & alive[:, None]
        )
        any_match = match.any(dim=1)
        # First matching column (duplicates take the first).
        cols = torch.arange(width, device=device)
        first_col = torch.where(match, cols[None, :], width).min(dim=1).values
        new_row = start + first_col.clamp(max=width - 1)

        emitted[:, level] = torch.where(any_match, target.squeeze(1), emitted[:, level])
        path_rows[:, level] = torch.where(
            any_match, new_row.to(torch.int32), path_rows[:, level]
        )
        accepted_len += any_match.to(torch.int32)
        cur_row = torch.where(any_match, new_row, cur_row)
        alive = alive & any_match

    # Bonus token: argmax of the deepest accepted row, at slot accepted_len.
    bonus = torch.gather(argmax_rows, 1, cur_row[:, None])
    emitted.scatter_(1, accepted_len.to(torch.int64)[:, None], bonus)
    return accepted_len, path_rows, emitted
