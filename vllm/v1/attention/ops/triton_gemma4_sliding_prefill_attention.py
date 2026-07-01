# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import torch

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import KVQuantMode


@triton.jit
def _gemma4_sliding_prefill_fp8_kernel(
    q,
    k,
    v,
    out,
    block_table,
    q_scale,
    k_scale,
    v_scale,
    q_len,
    seq_len,
    context_len,
    softmax_scale,
    q_stride_0: tl.constexpr,
    q_stride_1: tl.constexpr,
    out_stride_0: tl.constexpr,
    out_stride_1: tl.constexpr,
    k_stride_0: tl.constexpr,
    k_stride_1: tl.constexpr,
    k_stride_2: tl.constexpr,
    k_stride_3: tl.constexpr,
    v_stride_0: tl.constexpr,
    v_stride_1: tl.constexpr,
    v_stride_2: tl.constexpr,
    v_stride_3: tl.constexpr,
    block_table_stride_1: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_N: tl.constexpr,
    HEAD: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
):
    q_block = tl.program_id(0)
    kv_head = tl.program_id(1)

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD)
    offs_n = tl.arange(0, TILE_N)

    q_pos = q_block * BLOCK_Q + offs_m // 2
    q_head = kv_head * 2 + offs_m % 2
    q_mask = q_pos < q_len

    q_offsets = (
        q_pos[:, None] * q_stride_0
        + q_head[:, None] * q_stride_1
        + offs_d[None, :]
    )
    q_tile = tl.load(q + q_offsets, mask=q_mask[:, None], other=0.0)

    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.full([BLOCK_M], 1.0, tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD], tl.float32)

    qpos_lo = q_block * BLOCK_Q
    qpos_hi = tl.minimum(qpos_lo + BLOCK_Q - 1, q_len - 1)
    first_allowed = context_len + qpos_lo - WINDOW + 1
    last_allowed = context_len + qpos_hi
    loop_lo = tl.maximum(0, first_allowed // TILE_N)
    loop_hi = tl.minimum((last_allowed // TILE_N) + 1,
                         (seq_len + TILE_N - 1) // TILE_N)

    score_scale = softmax_scale * q_scale * k_scale
    value_scale = v_scale

    for tile_idx in range(loop_lo, loop_hi):
        seq_offsets = tile_idx * TILE_N + offs_n
        tile_mask = seq_offsets < seq_len
        logical_block = seq_offsets // BLOCK_SIZE
        physical_block = tl.load(
            block_table + logical_block * block_table_stride_1,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)
        block_offsets = seq_offsets % BLOCK_SIZE

        k_offsets = (
            physical_block[None, :] * k_stride_0
            + block_offsets[None, :] * k_stride_1
            + kv_head * k_stride_2
            + offs_d[:, None] * k_stride_3
        )
        v_offsets = (
            physical_block[:, None] * v_stride_0
            + block_offsets[:, None] * v_stride_1
            + kv_head * v_stride_2
            + offs_d[None, :] * v_stride_3
        )

        k_tile = tl.load(k + k_offsets, mask=tile_mask[None, :], other=0.0)
        v_tile = tl.load(v + v_offsets, mask=tile_mask[:, None], other=0.0)

        scores = tl.dot(q_tile, k_tile) * score_scale
        query_abs = context_len + q_pos
        keep = (
            q_mask[:, None]
            & tile_mask[None, :]
            & (seq_offsets[None, :] <= query_abs[:, None])
            & ((query_abs[:, None] - seq_offsets[None, :]) < WINDOW)
        )
        scores = tl.where(keep, scores, float("-inf"))

        m_new = tl.maximum(m_i, tl.max(scores, axis=1))
        m_new = tl.where(m_new > float("-inf"), m_new, 0.0)
        p = tl.exp(scores - m_new[:, None])
        alpha = tl.exp(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
        m_i = m_new

    acc = (acc / l_i[:, None]) * value_scale
    out_offsets = (
        q_pos[:, None] * out_stride_0
        + q_head[:, None] * out_stride_1
        + offs_d[None, :]
    )
    tl.store(out + out_offsets, acc, mask=q_mask[:, None])


def _is_scalar_or_broadcast_scale(scale: torch.Tensor | float | None) -> bool:
    if scale is None:
        return False
    if isinstance(scale, float):
        return True
    if scale.numel() == 1:
        return True
    return all(stride == 0 for stride in scale.stride())


def gemma4_sliding_prefill_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    seqused_k: torch.Tensor,
    max_seqlen_k: int,
    block_table: torch.Tensor,
    q_descale: torch.Tensor | None,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    kv_quant_mode: KVQuantMode,
    softmax_scale: float,
    causal: bool | torch.Tensor,
    window_size: tuple[int, int],
    softcap: float,
    output_scale: torch.Tensor | None,
    alibi_slopes: torch.Tensor | None,
    use_alibi_sqrt: bool,
    qq_bias: torch.Tensor | None,
    sinks: torch.Tensor | None,
    mm_prefix_range: torch.Tensor | None,
    chunk_lookback: int,
    use_td: bool,
) -> str | None:
    if q.shape[0] == 0:
        return "empty_q"
    if (
        cu_seqlens_q.numel() != 2
        or seqused_k.numel() != 1
        or block_table.ndim != 2
        or block_table.shape[0] != 1
    ):
        return "not_single_sequence"
    if q.shape[0] != max_seqlen_q:
        return "query_len_mismatch"
    if max_seqlen_q <= 1:
        return "decode"
    if max_seqlen_k < max_seqlen_q:
        return "invalid_context"
    if causal is not True:
        return "causal"
    if q.shape[1] != 32 or q.shape[2] != 256:
        return "query_shape"
    if k.shape[1] != 16 or k.shape[2] != 16 or k.shape[3] != 256:
        return "key_shape"
    if v.shape != k.shape:
        return "value_shape"
    if q.stride(2) != 1 or out.stride(2) != 1:
        return "head_stride"
    if window_size != (1023, 0):
        return "window"
    if q.dtype != current_platform.fp8_dtype():
        return "query_dtype"
    if kv_quant_mode != KVQuantMode.FP8_PER_TENSOR:
        return "kv_quant_mode"
    if not (
        _is_scalar_or_broadcast_scale(q_descale)
        and _is_scalar_or_broadcast_scale(k_descale)
        and _is_scalar_or_broadcast_scale(v_descale)
    ):
        return "descale"
    if softcap != 0.0:
        return "softcap"
    if output_scale is not None:
        return "output_scale"
    if alibi_slopes is not None or use_alibi_sqrt:
        return "alibi"
    if qq_bias is not None or sinks is not None or mm_prefix_range is not None:
        return "extra_bias_or_prefix"
    if chunk_lookback != -1 or use_td:
        return "unsupported_backend_mode"

    block_q = 8
    _gemma4_sliding_prefill_fp8_kernel[
        (triton.cdiv(max_seqlen_q, block_q), k.shape[2])
    ](
        q,
        k,
        v,
        out,
        block_table,
        q_descale,
        k_descale,
        v_descale,
        max_seqlen_q,
        max_seqlen_k,
        max_seqlen_k - max_seqlen_q,
        softmax_scale,
        q.stride(0),
        q.stride(1),
        out.stride(0),
        out.stride(1),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        block_table.stride(1),
        BLOCK_Q=block_q,
        BLOCK_M=block_q * 2,
        TILE_N=64,
        HEAD=256,
        BLOCK_SIZE=k.shape[1],
        WINDOW=1024,
        num_warps=4,
        num_stages=3,
    )
    return None
