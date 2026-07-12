# SPDX-License-Identifier: Apache-2.0
"""FA4 (CuTeDSL SM90) small-q route for the Gemma-4 GLOBAL-layer warm-suffix prefill.

Target (suffix-prefill-decomp DECOMP.md): the M7 flash-global fire at q≈55 over the
~9.6k cached prefix is ~1.1ms/fire, latency-bound at 1% of DRAM peak (1 CTA/SM,
sequential page-16 K-loop, flat in q 32→256). 11 fires/mixed-step = +14.6ms/step.

This route sends the q∈[MIN_Q, MAX_Q) GLOBAL prefill bucket to FA4's paged
split-KV forward instead:
- KV: fp8 paged, read DIRECTLY via the page table (paged_kv_non_tma path — no
  gather, no scratch; the house microbench showed cp.async ≥ TMA at page-16).
- Q: native fp8 passthrough with q_descale (fp8 QK WGMMA — the Arm-B production
  arithmetic contract). A bf16 query has no scale — fail closed to the M7 route.
- Split-KV: `num_splits=0` → FA4's occupancy heuristic (measured ≈ best at every
  shape in the [32,256) bucket; real fp32-partials LSE combine, NOT the M7 split
  path whose flat tax was measured at +28%).

Measured op-level (L2-defeated rotating cases, exact prod contract, H100):
q55/9.6k 267µs = 4.37x vs incumbent split-1; q32/9.6k 213µs = 5.49x; no shape in
q∈[32,256) regresses (worst 1.79x @ q256/c4096). Quality is adjudicated by the
teacher-referenced matrix (M5), not op parity — fp8-QK-dot error class is ~3-8e-3
vs fp32 (Arm-B class) vs the incumbent bf16-dequant-dot's ~1e-4.

Gated by ``VLLM_WONDERFUL_SMALLQ_GLOBAL`` (default off). Runs eager — prefill is
not CUDA-graph captured (uniform_decode gate upstream).
"""
from __future__ import annotations

import torch

_fa4_fwd = None


def _get_fa4_fwd():
    global _fa4_fwd
    if _fa4_fwd is None:
        from flash_attn.cute.interface import _flash_attn_fwd
        _fa4_fwd = _flash_attn_fwd
    return _fa4_fwd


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
) -> None:
    """FA4 paged split-KV forward for the small-q global bucket.

    The page table may cover more KV than ``max_seqlen_k`` (vLLM allocates
    ahead); FA4 asserts ``page_table.shape[1] == ceil(max_seqlen_k / page)`` so
    the table is sliced to the covering prefix. ``seqused_k`` bounds the actual
    reads per sequence.
    """
    fa4_fwd = _get_fa4_fwd()
    page = key_cache.shape[1]
    n_pages_needed = (max_seqlen_k + page - 1) // page
    pt = block_table
    if pt.shape[1] != n_pages_needed:
        pt = pt[:, :n_pages_needed]
    o, _ = fa4_fwd(
        query,
        key_cache,
        value_cache,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=n_pages_needed * page,
        seqused_k=seqused_k,
        page_table=pt,
        softmax_scale=softmax_scale,
        causal=True,
        # Split policy (measured, m3_mixed sweep): FA4's own heuristic
        # under-splits the production co-batched launch (9x q5 verify rows +
        # 1x q55 suffix -> 1.89x vs 2.71x at sp4). Fixed 4 splits wins every
        # small-total-q shape (single q55 4.37x, mixed 2.71x, ragged 4.61x);
        # larger launches (2+ prefills, q>=160) do best on the heuristic.
        num_splits=4 if query.shape[0] <= 128 else 0,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
    )
    out.copy_(o.to(out.dtype))
