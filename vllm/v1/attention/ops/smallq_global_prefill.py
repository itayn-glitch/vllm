# SPDX-License-Identifier: Apache-2.0
"""FA4 (CuTeDSL SM90) small-q route for the Gemma-4 GLOBAL-layer warm-suffix prefill.

Target (suffix-prefill-decomp DECOMP.md): the M7 flash-global fire at q≈55 over the
~9.6k cached prefix is ~1.1ms/fire, latency-bound at 1% of DRAM peak (1 CTA/SM,
sequential page-16 K-loop, flat in q 32→256). 11 fires/mixed-step = +14.6ms/step.

This route sends the q∈[MIN_Q, MAX_Q) GLOBAL prefill bucket to FA4's split-KV
forward (real fp32-partials LSE combine — NOT the M7 split path whose flat tax
was measured at +28%). Split policy (measured, m3_mixed sweep): FA4's own
heuristic under-splits the production co-batched launch → fixed 4 splits when
total_q ≤ 128, else the heuristic.

MODES (``VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE``, read once at import):
- ``bf16`` (default — the PROMOTABLE arithmetic): dequantize fp8 KV → bf16 into
  a PADDED contiguous scratch (one fused Triton gather/dequant kernel; k_scale/
  v_scale baked). Seq i lands at offset i*max_seqlen_k, so cu_seqlens_k is
  host-computable with ZERO device syncs; FA4 reads only real rows via
  seqused_k. Query dequantized exactly as the M7 route does. This reproduces
  M7's bf16-dequant-dot contract — the arithmetic the teacher gate has twice
  blessed (M7-audit; FA4 Arm-A).
- ``fp8``: direct paged fp8-QK passthrough with descales (the measured 4.37x
  speed ceiling; teacher matrix at full exposure scored it BELOW the incumbent
  — results/smallq-kernel/M5 — kept as a documented ceiling/experiment arm).

Gated by ``VLLM_WONDERFUL_SMALLQ_GLOBAL`` (default off). Runs eager — prefill is
not CUDA-graph captured (uniform_decode gate upstream).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_fa4_fwd = None


def _resolve_mode() -> str:
    """Registered typed env (vllm.envs) with a plain-os fallback so the module
    also works standalone in the op harness outside a vLLM tree."""
    try:
        from vllm import envs as _envs
        return _envs.VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE
    except Exception:
        return os.getenv("VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE", "bf16")


_MODE = _resolve_mode()

# Reusable padded bf16 KV scratch (grown on demand, never shrunk), per device.
_scratch: dict = {}


def route_bucket_ok(max_seqlen_q: int, min_q: int = 32, max_q: int = 256) -> bool:
    """The q-bucket predicate of the SMALLQ dispatch (triton_attn.py) —
    mirrors `MIN_Q <= max_seqlen_q < MAX_Q` exactly; unit-tested for boundaries."""
    return min_q <= max_seqlen_q < max_q


def route_volume_ok(num_seqs: int, max_seqlen_k: int,
                    max_vol: int = 65536) -> bool:
    """The volume predicate of the SMALLQ dispatch — mirrors
    `num_seqs * max_seqlen_k <= MAX_VOL` exactly. max_vol=0 disables routing."""
    return num_seqs * max_seqlen_k <= max_vol


def _get_fa4_fwd():
    global _fa4_fwd
    if _fa4_fwd is None:
        from flash_attn.cute.interface import _flash_attn_fwd
        _fa4_fwd = _flash_attn_fwd
    return _fa4_fwd


def _get_scratch(total: int, num_kv_heads: int, head_dim: int, device):
    buf = _scratch.get(device)
    if buf is None or buf[0].shape[0] < total:
        cap = 1 << (max(total, 4096) - 1).bit_length()
        k = torch.empty(cap, num_kv_heads, head_dim, device=device,
                        dtype=torch.bfloat16)
        v = torch.empty(cap, num_kv_heads, head_dim, device=device,
                        dtype=torch.bfloat16)
        buf = (k, v)
        _scratch[device] = buf
    return buf[0], buf[1]


@triton.jit
def _dequant_gather_kernel(
    k_cache_ptr, v_cache_ptr,      # [n_blocks, PAGE, HK, D] fp8
    k_out_ptr, v_out_ptr,          # [>= b*max_k, HK, D] bf16 (padded layout)
    bt_ptr,                        # [b, bt_stride0] int32
    seqused_ptr,                   # [b] int32
    k_scale, v_scale,              # per-tensor floats
    bt_stride0,
    cache_block_stride,            # key_cache.stride(0) in elements
    max_k,                         # padded per-seq stride (tokens)
    n_pages_max,
    PAGE: tl.constexpr, HD: tl.constexpr, CHUNK: tl.constexpr,
):
    pid = tl.program_id(0)
    seq = pid // n_pages_max
    pg = pid % n_pages_max
    used = tl.load(seqused_ptr + seq)
    base_tok = pg * PAGE
    if base_tok >= used:
        return
    blk = tl.load(bt_ptr + seq * bt_stride0 + pg).to(tl.int64)
    n_tok = tl.minimum(PAGE, used - base_tok)
    src0 = blk * cache_block_stride
    dst0 = (seq.to(tl.int64) * max_k + base_tok) * HD
    tok = tl.arange(0, PAGE)
    tok_ok = tok < n_tok
    for c in tl.static_range(HD // CHUNK):
        offs = c * CHUNK + tl.arange(0, CHUNK)
        idx = tok[:, None] * HD + offs[None, :]
        kk = tl.load(k_cache_ptr + src0 + idx, mask=tok_ok[:, None],
                     other=0.0).to(tl.float32)
        tl.store(k_out_ptr + dst0 + idx, (kk * k_scale).to(tl.bfloat16),
                 mask=tok_ok[:, None])
        vv = tl.load(v_cache_ptr + src0 + idx, mask=tok_ok[:, None],
                     other=0.0).to(tl.float32)
        tl.store(v_out_ptr + dst0 + idx, (vv * v_scale).to(tl.bfloat16),
                 mask=tok_ok[:, None])


def smallq_global_prefill_attention(
    *,
    query: torch.Tensor,          # [total_q, H, D] fp8 (caller-gated)
    key_cache: torch.Tensor,      # [num_pages, page, HK, D] fp8
    value_cache: torch.Tensor,    # [num_pages, page, HK, D] fp8
    out: torch.Tensor,            # [total_q, H, D] bf16, written in place
    cu_seqlens_q: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    seqused_k: torch.Tensor,
    block_table: torch.Tensor,
    q_descale: torch.Tensor,      # [b, HK] fp32
    k_descale: torch.Tensor,      # [b, HK] fp32
    v_descale: torch.Tensor,      # [b, HK] fp32
    softmax_scale: float,
    q_scale_float: float,
    k_scale_float: float,
    v_scale_float: float,
) -> None:
    fa4_fwd = _get_fa4_fwd()
    page = key_cache.shape[1]
    n_pages_needed = (max_seqlen_k + page - 1) // page
    num_splits = 4 if query.shape[0] <= 128 else 0

    if _MODE == "fp8":
        pt = block_table
        if pt.shape[1] != n_pages_needed:
            pt = pt[:, :n_pages_needed]
        o, _ = fa4_fwd(
            query, key_cache, value_cache,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=n_pages_needed * page,
            seqused_k=seqused_k,
            page_table=pt,
            softmax_scale=softmax_scale,
            causal=True,
            num_splits=num_splits,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        out.copy_(o.to(out.dtype))
        return

    # bf16 mode: dequant q exactly as the M7 route does, gather/dequant KV into
    # the padded bf16 scratch, then uniform-bf16 varlen split-KV.
    b = seqused_k.shape[0]
    num_kv_heads, head_dim = key_cache.shape[2], key_cache.shape[3]
    hd = num_kv_heads * head_dim
    max_k_pad = n_pages_needed * page
    k_scr, v_scr = _get_scratch(b * max_k_pad, num_kv_heads, head_dim,
                                query.device)
    _dequant_gather_kernel[(b * n_pages_needed,)](
        key_cache, value_cache,
        k_scr, v_scr,
        block_table, seqused_k,
        k_scale_float, v_scale_float,
        block_table.stride(0),
        key_cache.stride(0),
        max_k_pad, n_pages_needed,
        PAGE=page, HD=hd, CHUNK=256,
        num_warps=8,
    )
    q_bf16 = query.to(torch.bfloat16) * q_scale_float
    cu_k = torch.arange(0, b + 1, dtype=torch.int32,
                        device=query.device) * max_k_pad
    o, _ = fa4_fwd(
        q_bf16,
        k_scr[: b * max_k_pad],
        v_scr[: b * max_k_pad],
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_k_pad,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=True,
        num_splits=num_splits,
    )
    out.copy_(o.to(out.dtype))
