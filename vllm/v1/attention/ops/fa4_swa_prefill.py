# SPDX-License-Identifier: Apache-2.0
"""FA4 (CuTeDSL SM90) bf16 Arm-A kernel for the Gemma-4 SWA cold-prefill path.

The FA4 Arm-A kernel is bf16-only and its fast path is the *contiguous / varlen
bf16* layout (3.7-9.7x over the promoted Triton SWA kernel at head_dim=256,
window=1024, GQA 32:16). Our KV cache is fp8_e4m3 with block_size=16; the
kernel's paged-TMA path needs page_size=64 and bf16, so we cannot read the fp8
paged cache directly. This module dequant-gathers the fp8 paged K/V into
contiguous bf16 varlen scratch and routes to ``flash_attn_varlen_func``.

Perf-critical design (box-measured, results/fa4-integ):
- **SWA-union crop**: only the tokens the window can see are gathered —
  per sequence ``[max(0, seq_len - q_len - window_left), seq_len)`` — cutting
  the gather ~6x at a 9.7k prompt. The cropped ranges are precomputed in
  ``TritonAttentionMetadataBuilder.build`` (host-side seq lens, no device
  syncs on the hot path).
- **Fused gather+dequant**: one Triton kernel reads the block table and writes
  bf16 K *and* V directly into reusable scratch (allocated once, grown on
  demand) — no index_select / cast / mul transients per layer.
- **No silent fallback**: the precomputed indices are required; the caller's
  eligibility predicate must route to Triton when they are absent.

Only the large-q SWA *prefill* is routed here (occupancy-bound win); small-q
decode/verify stays on the promoted Triton two-regime kernel (latency-bound).
Gated by ``VLLM_WONDERFUL_FA4_SWA_PREFILL`` (default off).
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

# Cached kernel handle (import is lazy: the standalone FA4 CuTeDSL build is only
# present on serving images, not in CI).
_fa4_varlen = None

# Reusable bf16 K/V scratch, keyed by (device, num_kv_heads, head_dim); grown
# on demand, never shrunk. Prefill is eager and single-stream per engine, so a
# single scratch pair per geometry is safe to reuse across layers and steps.
_scratch: dict = {}


def _get_fa4_varlen():
    global _fa4_varlen
    if _fa4_varlen is None:
        from flash_attn.cute.interface import flash_attn_varlen_func
        _fa4_varlen = flash_attn_varlen_func
    return _fa4_varlen


def _get_scratch(
    total: int, num_kv_heads: int, head_dim: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (device, num_kv_heads, head_dim)
    buf = _scratch.get(key)
    if buf is None or buf[0].shape[0] < total:
        cap = max(total, 4096)
        cap = 1 << (cap - 1).bit_length()  # round up to pow2 to avoid regrowth
        k = torch.empty(
            cap, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        v = torch.empty_like(k)
        buf = (k, v)
        _scratch[key] = buf
    return buf[0][:total], buf[1][:total]


@triton.jit
def _gather_dequant_kv_kernel(
    k_cache_ptr,
    v_cache_ptr,
    k_out_ptr,
    v_out_ptr,
    seq_ids_ptr,
    within_pos_ptr,
    block_table_ptr,
    k_scale,
    v_scale,
    bt_stride0,
    cache_block_stride,
    BLOCK_SIZE: tl.constexpr,  # KV cache block size (tokens per block)
    HD: tl.constexpr,          # num_kv_heads * head_dim (contiguous per slot)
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
        kv = tl.load(k_cache_ptr + src + offs).to(tl.float32) * k_scale
        tl.store(k_out_ptr + dst + offs, kv.to(tl.bfloat16))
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
    q_scale: float | None,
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
    """Route a Gemma-4 SWA prefill batch through FA4 Arm-A (bf16).

    All gather indices are the SWA-union-cropped tensors precomputed in
    ``TritonAttentionMetadataBuilder.build`` (required — the caller's gate must
    exclude batches without them): ``gather_seq_ids``/``within_pos`` index the
    fp8 paged cache per cropped token, ``cu_seqlens_k``/``seqused_k`` describe
    the *cropped* K lengths. Causal masking in FA4 varlen is bottom-right
    aligned, so cropping the window prefix (and chunked prefill generally)
    keeps query/key alignment exact.

    Writes the result in place into ``out``. Runs eager (prefill is not
    CUDA-graph captured).
    """
    fa4_varlen = _get_fa4_varlen()
    device = query.device
    num_blocks, block_size, num_kv_heads, head_dim = key_cache.shape
    hd = num_kv_heads * head_dim
    total = gather_seq_ids.shape[0]

    # Q -> bf16 (dequant if the query was fp8-quantized).
    q = query
    if q_scale is not None and q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16).mul_(q_scale)
    elif q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16)

    k_bf16, v_bf16 = _get_scratch(total, num_kv_heads, head_dim, device)

    # Fused gather + dequant of the cropped K/V union (one launch, K and V).
    _gather_dequant_kv_kernel[(total,)](
        key_cache,
        value_cache,
        k_bf16,
        v_bf16,
        gather_seq_ids,
        within_pos,
        block_table,
        k_scale,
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
        q,
        k_bf16,
        v_bf16,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_k=seqused_k,
        softmax_scale=softmax_scale,
        causal=True,
        window_size=(window_left, 0),
        learnable_sink=learnable_sink,
        softcap=softcap,
    )
    if isinstance(o, tuple):
        o = o[0]
    out.copy_(o.to(out.dtype))
