# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from __future__ import annotations

from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.v1.kv_cache_interface import KVQuantMode


@triton.jit
def _grouped_sliding256_decode_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    block_table_ptr,
    seq_lens_ptr,
    out_ptr,
    stride_q0: tl.constexpr,
    stride_q1: tl.constexpr,
    stride_q2: tl.constexpr,
    stride_k0: tl.constexpr,
    stride_k1: tl.constexpr,
    stride_k2: tl.constexpr,
    stride_k3: tl.constexpr,
    stride_v0: tl.constexpr,
    stride_v1: tl.constexpr,
    stride_v2: tl.constexpr,
    stride_v3: tl.constexpr,
    stride_bt0: tl.constexpr,
    stride_bt1: tl.constexpr,
    stride_o0: tl.constexpr,
    stride_o1: tl.constexpr,
    stride_o2: tl.constexpr,
    q_scale,
    k_scale,
    v_scale,
    softmax_scale,
    BLOCK_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    Q_PER_KV: tl.constexpr,
    WINDOW: tl.constexpr,
):
    seq = tl.program_id(0)
    kvh = tl.program_id(1)
    offs_q = tl.arange(0, Q_PER_KV)
    offs_d = tl.max_contiguous(tl.arange(0, HEAD_SIZE_PADDED), 16)
    offs_t = tl.max_contiguous(tl.arange(0, TILE_SIZE), 16)
    qh = kvh * Q_PER_KV + offs_q
    dim_mask = offs_d < HEAD_SIZE

    q_base = q_ptr + seq * stride_q0 + qh[:, None] * stride_q1
    Q = tl.load(
        q_base + offs_d[None, :] * stride_q2,
        mask=dim_mask[None, :],
        other=0.0,
    )
    seq_len = tl.load(seq_lens_ptr + seq)
    first = tl.maximum(0, seq_len - WINDOW)

    M = tl.full((Q_PER_KV,), -float("inf"), tl.float32)
    L = tl.full((Q_PER_KV,), 1.0, tl.float32)
    acc = tl.zeros((Q_PER_KV, HEAD_SIZE_PADDED), tl.float32)

    score_scale = softmax_scale * q_scale * k_scale

    for tile_start in range(0, WINDOW, TILE_SIZE):
        pos = first + tile_start + offs_t
        valid = pos < seq_len
        logical_block = pos // BLOCK_SIZE
        token = pos - logical_block * BLOCK_SIZE
        phys = tl.load(
            block_table_ptr + seq * stride_bt0 + logical_block * stride_bt1,
            mask=valid,
            other=0,
        ).to(tl.int64)

        k_base = (
            k_ptr
            + phys[None, :] * stride_k0
            + token[None, :] * stride_k1
            + kvh * stride_k2
        )
        v_base = (
            v_ptr
            + phys[:, None] * stride_v0
            + token[:, None] * stride_v1
            + kvh * stride_v2
        )
        k_base = tl.multiple_of(k_base, (16, 16))
        v_base = tl.multiple_of(v_base, (16, 16))
        K_load = tl.load(
            k_base + offs_d[:, None] * stride_k3,
            mask=dim_mask[:, None] & valid[None, :],
            other=0.0,
        )
        V_load = tl.load(
            v_base + offs_d[None, :] * stride_v3,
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

    tl.store(
        out_ptr + seq * stride_o0 + qh[:, None] * stride_o1 + offs_d[None, :] * stride_o2,
        (acc / L[:, None]) * v_scale,
        mask=dim_mask[None, :],
    )


def gemma4_grouped_sliding_decode_attention(
    q,
    k,
    v,
    out,
    seqused_k,
    block_table,
    q_descale,
    k_descale,
    v_descale,
    kv_quant_mode,
    softmax_scale,
    window_size,
    softcap,
    output_scale,
    qq_bias,
    sinks,
    mm_prefix_range,
    chunk_lookback,
    use_td,
) -> bool:
    if q.shape[0] == 0:
        return False
    if q.shape[2] != 256:
        return False
    if q.shape[1] != 32 or k.shape[2] != 16:
        return False
    if q.shape[1] % k.shape[2] != 0:
        return False
    if window_size != (1023, 0):
        return False
    if k.shape[1] != 16:
        return False
    if q.dtype != current_platform.fp8_dtype():
        return False
    if kv_quant_mode != KVQuantMode.FP8_PER_TENSOR:
        return False
    if not (
        isinstance(q_descale, float)
        and isinstance(k_descale, float)
        and isinstance(v_descale, float)
    ):
        return False
    if softcap != 0.0 or output_scale is not None:
        return False
    if qq_bias is not None or sinks is not None or mm_prefix_range is not None:
        return False
    if chunk_lookback != -1 or use_td:
        return False

    q_per_kv = q.shape[1] // k.shape[2]
    _grouped_sliding256_decode_kernel[(q.shape[0], k.shape[2])](
        q,
        k,
        v,
        block_table,
        seqused_k,
        out,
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
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        k.shape[1],
        q.shape[2],
        256,
        32,
        q_per_kv,
        1024,
        num_warps=4,
        num_stages=3,
    )
    return True
