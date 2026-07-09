# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

import os

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.attention.ops.triton_unified_attention import reduce_segments
from vllm.v1.kv_cache_interface import KVQuantMode


@triton.jit
def _grouped_global_segment_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    block_table_ptr,
    seq_lens_ptr,
    seg_out_ptr,
    seg_m_ptr,
    seg_l_ptr,
    stride_q0,
    stride_q1,
    stride_q2,
    stride_k0,
    stride_k1,
    stride_k2,
    stride_k3,
    stride_v0,
    stride_v1,
    stride_v2,
    stride_v3,
    stride_bt0,
    stride_bt1,
    q_scale,
    k_scale,
    v_scale,
    softmax_scale,
    BLOCK_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    NUM_Q_HEADS: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
    TILES_PER_SEGMENT,
):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    seg = tl.program_id(2)
    offs_q = tl.arange(0, Q_PER_KV)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    qh = kvh * Q_PER_KV + offs_q
    dim_mask = offs_d < HEAD_SIZE

    Q = tl.load(
        q_ptr
        + seq * stride_q0
        + qh[:, None] * stride_q1
        + offs_d[None, :] * stride_q2,
        mask=dim_mask[None, :],
        other=0.0,
    )
    seq_len = tl.load(seq_lens_ptr + seq)
    M = tl.full((Q_PER_KV,), -float("inf"), tl.float32)
    L = tl.full((Q_PER_KV,), 1.0, tl.float32)
    acc = tl.zeros((Q_PER_KV, HEAD_SIZE_PADDED), tl.float32)

    score_scale = softmax_scale * q_scale * k_scale

    for local_tile in range(0, TILES_PER_SEGMENT):
        pos = (seg * TILES_PER_SEGMENT + local_tile) * TILE_SIZE + offs_t
        valid = pos < seq_len
        logical_block = pos // BLOCK_SIZE
        token = pos - logical_block * BLOCK_SIZE
        phys = tl.load(
            block_table_ptr + seq * stride_bt0 + logical_block * stride_bt1,
            mask=valid,
            other=0,
        ).to(tl.int64)

        K_load = tl.load(
            k_ptr
            + phys[None, :] * stride_k0
            + token[None, :] * stride_k1
            + kvh * stride_k2
            + offs_d[:, None] * stride_k3,
            mask=dim_mask[:, None] & valid[None, :],
            other=0.0,
        )
        V_load = tl.load(
            v_ptr
            + phys[:, None] * stride_v0
            + token[:, None] * stride_v1
            + kvh * stride_v2
            + offs_d[None, :] * stride_v3,
            mask=valid[:, None] & dim_mask[None, :],
            other=0.0,
        )
        K = K_load.to(Q.dtype)
        V = V_load.to(Q.dtype)
        S = score_scale * tl.dot(Q, K)
        S = tl.where(valid[None, :], S, -float("inf"))

        m_new = tl.maximum(M, tl.max(S, axis=1))
        m_new = tl.where(m_new > -float("inf"), m_new, 0.0)
        P = tl.exp(S - m_new[:, None])
        alpha = tl.exp(M - m_new)
        L = L * alpha + tl.sum(P, axis=1)
        acc = acc * alpha[:, None] + tl.dot(P.to(V.dtype), V)
        M = m_new

    segm_output_offset = (
        seq * (NUM_Q_HEADS * NUM_SEGMENTS * HEAD_SIZE_PADDED)
        + qh[:, None] * (NUM_SEGMENTS * HEAD_SIZE_PADDED)
        + seg * HEAD_SIZE_PADDED
        + offs_d[None, :]
    )
    tl.store(
        seg_out_ptr + segm_output_offset,
        acc * v_scale,
        mask=dim_mask[None, :],
    )

    segm_scalar_offset = (
        seq * (NUM_Q_HEADS * NUM_SEGMENTS) + qh * NUM_SEGMENTS + seg
    )
    tl.store(seg_m_ptr + segm_scalar_offset, M)
    tl.store(seg_l_ptr + segm_scalar_offset, L)


def gemma4_grouped_global_decode_attention(
    q,
    k,
    v,
    out,
    cu_seqlens_q,
    seqused_k,
    max_seqlen_k,
    block_table,
    k_descale,
    v_descale,
    kv_quant_mode,
    softmax_scale,
    window_size,
    softcap,
    q_descale,
    output_scale,
    qq_bias,
    sinks,
    mm_prefix_range,
    chunk_lookback,
    num_par_softmax_segments,
    softmax_segm_output,
    softmax_segm_max,
    softmax_segm_expsum,
) -> bool:
    if q.shape[0] > 16:
        return False
    if q.shape[2] != 512:
        return False
    # Head-count guard.
    #
    # Default (VLLM_WONDERFUL_DRAFT_GROUPED=0): keep the exact (32 q-heads,
    # 4 kv-heads) allowlist so the shipped target global-decode path is
    # byte-identical.
    #
    # Env-gated widening (VLLM_WONDERFUL_DRAFT_GROUPED=1): admit the MTP
    # drafter's q=1 global attention over the shared ~11k target KV. The
    # segment kernel is generic in head counts (NUM_Q_HEADS / Q_PER_KV are
    # constexprs, JIT-specialized per shape), so we only require a
    # GQA-divisible layout with a power-of-two Q_PER_KV -- tl.arange(0,
    # Q_PER_KV) needs a pow2 length. head_dim is already pinned to 512 above.
    # Lossless caveats are unchanged from the target path (split-KV reduction
    # order is not bit-exact; bf16 argmax near-ties can flip).
    if os.getenv("VLLM_WONDERFUL_DRAFT_GROUPED", "0") == "1":
        if k.shape[2] < 1 or q.shape[1] % k.shape[2] != 0:
            return False
        q_per_kv_chk = q.shape[1] // k.shape[2]
        if q_per_kv_chk < 1 or (q_per_kv_chk & (q_per_kv_chk - 1)) != 0:
            return False
    else:
        if q.shape[1] != 32 or k.shape[2] != 4:
            return False
        if q.shape[1] % k.shape[2] != 0:
            return False
    if window_size != (-1, -1) or k.shape[1] not in (16, 32):
        return False
    if k.shape[0] < 1024:
        return False
    if q.dtype != current_platform.fp8_dtype():
        return False
    if kv_quant_mode != KVQuantMode.FP8_PER_TENSOR:
        return False
    if q_descale is None or k_descale is None or v_descale is None:
        return False
    if softcap != 0.0 or output_scale is not None:
        return False
    if qq_bias is not None or sinks is not None or mm_prefix_range is not None:
        return False
    if chunk_lookback != -1:
        return False
    if num_par_softmax_segments not in (16, 32):
        return False
    if (
        softmax_segm_output is None
        or softmax_segm_max is None
        or softmax_segm_expsum is None
    ):
        return False
    if q.shape[0] > softmax_segm_output.shape[0]:
        return False

    q_per_kv = q.shape[1] // k.shape[2]
    tile_size = 32
    tiles_per_segment = (
        max_seqlen_k + (num_par_softmax_segments * tile_size) - 1
    ) // (num_par_softmax_segments * tile_size)
    _grouped_global_segment_kernel[(q.shape[0], k.shape[2], num_par_softmax_segments)](
        q,
        k,
        v,
        block_table,
        seqused_k,
        softmax_segm_output,
        softmax_segm_max,
        softmax_segm_expsum,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(3),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        v.stride(3),
        block_table.stride(0),
        block_table.stride(1),
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        k.shape[1],
        q.shape[2],
        512,
        tile_size,
        q.shape[1],
        q_per_kv,
        num_par_softmax_segments,
        tiles_per_segment,
        num_warps=4,
    )
    reduce_segments[(q.shape[0], q.shape[1])](
        output_ptr=out,
        segm_output_ptr=softmax_segm_output,
        segm_max_ptr=softmax_segm_max,
        segm_expsum_ptr=softmax_segm_expsum,
        seq_lens_ptr=seqused_k,
        num_seqs=q.shape[0],
        num_query_heads=q.shape[1],
        out_scale_inv=1.0,
        output_stride_0=out.stride(0),
        output_stride_1=out.stride(1),
        block_table_stride=block_table.stride(0),
        TILE_SIZE=32,
        HEAD_SIZE=q.shape[2],
        HEAD_SIZE_PADDED=512,
        query_start_len_ptr=cu_seqlens_q,
        BLOCK_Q=1,
        NUM_SEGMENTS_PER_SEQ=num_par_softmax_segments,
        USE_FP8=False,
    )
    return True
