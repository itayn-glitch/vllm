# SPDX-License-Identifier: Apache-2.0
"""FA4 (CuTeDSL SM90) Arm-B route for the Gemma-4 SWA cold-prefill path.

ARCHITECTURE (post correctness-audit, .cache/fa4-correctness-audit.md): the
original Arm-A route dequantized Q/K to bf16 and dotted in bf16 — more accurate
than production in isolation, but a DIFFERENT arithmetic contract from the
promoted fp8-QK Triton path; 50 SWA layers of that pairwise difference produced
the teacher-forced drift. This route keeps the production contract:

- Q: native fp8, NO dequant (passthrough).
- K: gathered as contiguous fp8, NO dequant.
- QK: native fp8 WGMMA; ``q_scale * k_scale`` folded into softmax_scale
  (the fa4-hybrid Arm-B design — zero in-kernel descale work).
- V: gathered + dequantized to bf16 scratch (temporary, cropped — the
  persistent hot-V ring was a decode need; this route is prefill-only).
- PV: bf16 MN-major, transpose-free.

The gather is CROPPED to the SWA union each query chunk can see (per seq
``[max(0, seq_len - q_len - window_left), seq_len)``) with indices precomputed
in ``TritonAttentionMetadataBuilder.build`` (no hot-path host syncs), and runs
as ONE fused Triton kernel writing fp8 K + bf16 V into reusable scratch.
No silent fallback: missing metadata or a non-fp8 query or a fused
``output_scale`` makes the batch FA4-ineligible (routes to promoted Triton).
Gated by ``VLLM_WONDERFUL_FA4_SWA_PREFILL`` (default off).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

_fa4_varlen = None

# Reusable scratch keyed by (device, num_kv_heads, head_dim):
# (K fp8, V bf16). Grown on demand, never shrunk.
_scratch: dict = {}


def _get_fa4_varlen():
    global _fa4_varlen
    if _fa4_varlen is None:
        from flash_attn.cute.interface import flash_attn_varlen_func
        _fa4_varlen = flash_attn_varlen_func
    return _fa4_varlen


def _get_scratch(
    total: int,
    num_kv_heads: int,
    head_dim: int,
    device: torch.device,
    fp8_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, num_kv_heads, head_dim)
    buf = _scratch.get(key)
    if buf is None or buf[0].shape[0] < total:
        cap = max(total, 4096)
        cap = 1 << (cap - 1).bit_length()
        k = torch.empty(cap, num_kv_heads, head_dim, device=device, dtype=fp8_dtype)
        v = torch.empty(
            cap, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        buf = (k, v)
        _scratch[key] = buf
    return buf[0][:total], buf[1][:total]


@triton.jit
def _gather_kv_kernel(
    k_cache_ptr,
    v_cache_ptr,
    k_out_ptr,       # fp8 out: K passthrough, no dequant
    v_out_ptr,       # bf16 out: V dequantized with v_scale
    seq_ids_ptr,
    within_pos_ptr,
    block_table_ptr,
    v_scale,
    bt_stride0,
    cache_block_stride,
    BLOCK_SIZE: tl.constexpr,
    HD: tl.constexpr,
    CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    sid = tl.load(seq_ids_ptr + pid)
    pos = tl.load(within_pos_ptr + pid)
    lblk = pos // BLOCK_SIZE
    wblk = pos % BLOCK_SIZE
    phys = tl.load(block_table_ptr + sid * bt_stride0 + lblk).to(tl.int64)
    src = phys * cache_block_stride + wblk * HD
    dst = pid.to(tl.int64) * HD
    for c in tl.static_range(HD // CHUNK):
        offs = c * CHUNK + tl.arange(0, CHUNK)
        kv = tl.load(k_cache_ptr + src + offs)
        tl.store(k_out_ptr + dst + offs, kv)  # fp8 -> fp8 passthrough
        vv = tl.load(v_cache_ptr + src + offs).to(tl.float32) * v_scale
        tl.store(v_out_ptr + dst + offs, vv.to(tl.bfloat16))


def fa4_swa_prefill_attention(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    block_table: torch.Tensor,
    q_scale: float,
    k_scale: float,
    v_scale: float,
    softmax_scale: float,
    window_left: int,
    softcap: float,
    sinks: torch.Tensor | None,
    gather_seq_ids: torch.Tensor,
    within_pos: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    seqused_k: torch.Tensor,
) -> None:
    """Route a Gemma-4 SWA prefill batch through the FA4 Arm-B path.

    ``query`` MUST be fp8 (the caller's gate enforces it); it is passed to the
    kernel untouched, with ``softmax_scale * q_scale * k_scale`` folded so the
    fp8 QK WGMMA needs no in-kernel descale. K is gathered fp8, V is gathered +
    dequantized to bf16 (``v_scale`` baked). Writes into ``out`` in place.
    Runs eager (prefill is not CUDA-graph captured).
    """
    fa4_varlen = _get_fa4_varlen()
    device = query.device
    num_blocks, block_size, num_kv_heads, head_dim = key_cache.shape
    hd = num_kv_heads * head_dim
    total = gather_seq_ids.shape[0]

    k_fp8, v_bf16 = _get_scratch(
        total, num_kv_heads, head_dim, device, key_cache.dtype
    )

    _gather_kv_kernel[(total,)](
        key_cache,
        value_cache,
        k_fp8,
        v_bf16,
        gather_seq_ids,
        within_pos,
        block_table,
        v_scale,
        block_table.stride(0),
        key_cache.stride(0),
        BLOCK_SIZE=block_size,
        HD=hd,
        CHUNK=1024,
        num_warps=8,
    )

    learnable_sink = None
    if sinks is not None:
        learnable_sink = sinks.to(torch.bfloat16)

    o = fa4_varlen(
        query,
        k_fp8,
        v_bf16,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale * q_scale * k_scale,
        causal=True,
        window_size=(window_left, 0),
        learnable_sink=learnable_sink,
        softcap=softcap,
    )
    if isinstance(o, tuple):
        o = o[0]
    out.copy_(o.to(out.dtype))
