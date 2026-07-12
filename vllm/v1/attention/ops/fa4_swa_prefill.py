# SPDX-License-Identifier: Apache-2.0
"""FA4 (CuTeDSL SM90) bf16 Arm-A kernel for the Gemma-4 SWA cold-prefill path.

The FA4 Arm-A kernel is bf16-only and, on this stack, its fast path is the
*contiguous / varlen bf16* layout (3.7-9.7x over the promoted Triton SWA kernel
at head_dim=256, window=1024, GQA 32:16). Our KV cache is fp8_e4m3 with
block_size=16; the kernel's paged-TMA path needs page_size=64 and bf16, so we
cannot read the fp8 paged cache directly. This module therefore dequant-gathers
the fp8 paged K/V of each sequence into a contiguous bf16 varlen buffer and
routes to ``flash_attn_varlen_func``. Q is dequantized to bf16 the same way the
promoted flash-global branch already does.

Only the large-q SWA *prefill* is routed here (occupancy-bound win); small-q
decode/verify stays on the promoted Triton two-regime kernel (latency-bound).
Gated by ``VLLM_WONDERFUL_FA4_SWA_PREFILL`` (default off).
"""
from __future__ import annotations

import torch

# Cached kernel handle (import is lazy: the standalone FA4 CuTeDSL build is only
# present on serving images, not in CI).
_fa4_varlen = None


def _get_fa4_varlen():
    global _fa4_varlen
    if _fa4_varlen is None:
        from flash_attn.cute.interface import flash_attn_varlen_func
        _fa4_varlen = flash_attn_varlen_func
    return _fa4_varlen


def _dequant_gather_kv(
    cache: torch.Tensor,
    block_table: torch.Tensor,
    seq_ids: torch.Tensor,
    within_pos: torch.Tensor,
    scale: float,
    block_size: int,
) -> torch.Tensor:
    """Reconstruct a contiguous bf16 varlen tensor from the fp8 paged cache.

    Args:
        cache: fp8 paged cache ``[num_blocks, block_size, num_kv_heads, head_dim]``.
        block_table: ``[num_seqs, max_blocks]`` int32 logical->physical block map.
        seq_ids: ``[total_k]`` per-token sequence index.
        within_pos: ``[total_k]`` per-token position within its sequence.
        scale: per-tensor fp8 dequant scale (``layer._k_scale_float`` etc.).
        block_size: KV cache block size (16 on this stack).

    Returns:
        ``[total_k, num_kv_heads, head_dim]`` bf16 dequantized KV.
    """
    num_blocks, bs, num_kv_heads, head_dim = cache.shape
    flat = cache.view(num_blocks * bs, num_kv_heads, head_dim)
    logical_blk = torch.div(within_pos, block_size, rounding_mode="floor")
    within_blk = within_pos - logical_blk * block_size
    phys_blk = block_table[seq_ids, logical_blk].to(torch.long)
    phys_slot = phys_blk * block_size + within_blk
    gathered = flat.index_select(0, phys_slot)  # fp8, [total_k, H, D]
    return gathered.to(torch.bfloat16).mul_(scale)


def fa4_swa_prefill_attention(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    out: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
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
    gather_seq_ids: torch.Tensor | None = None,
    within_pos: torch.Tensor | None = None,
    cu_seqlens_k: torch.Tensor | None = None,
) -> None:
    """Route a Gemma-4 SWA prefill batch through FA4 Arm-A (bf16).

    Dequant-gathers fp8 paged K/V into contiguous bf16 varlen buffers, dequants Q
    to bf16, and calls ``flash_attn_varlen_func`` with a left window. Writes the
    result in place into ``out``. Runs eager (prefill is not CUDA-graph captured).

    ``gather_seq_ids``/``within_pos``/``cu_seqlens_k`` are the gather indices
    precomputed in ``TritonAttentionMetadataBuilder.build`` (fast path, no host
    syncs); if any is None a slow per-call construction is used (measured flat
    ~0.6-0.8 ms tax — acceptable only as a fallback).
    """
    fa4_varlen = _get_fa4_varlen()
    device = query.device
    block_size = key_cache.shape[1]

    # Q -> bf16 (dequant if the query was fp8-quantized).
    q = query
    if q_scale is not None and q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16).mul_(q_scale)
    elif q.dtype != torch.bfloat16:
        q = q.to(torch.bfloat16)

    # Per-token (seq_id, within-seq pos) index for the varlen K/V gather.
    # Fast path: indices precomputed in TritonAttentionMetadataBuilder.build.
    # Fallback: per-call construction — the .item() host-sync +
    # repeat_interleave/arange measured a flat ~0.6-0.8 ms tax on the box
    # (results/fa4-integ), which erases the FA4 win at short prefill (S~1k);
    # kept only for robustness (e.g. metadata built by a different builder).
    if (
        gather_seq_ids is not None
        and within_pos is not None
        and cu_seqlens_k is not None
    ):
        seq_ids = gather_seq_ids
    else:
        lens = seqused_k.to(torch.long)
        num_seqs = lens.shape[0]
        total_k = int(lens.sum().item())
        cu_seqlens_k = torch.zeros(
            num_seqs + 1, device=device, dtype=torch.int32
        )
        cu_seqlens_k[1:] = lens.cumsum(0).to(torch.int32)
        seq_ids = torch.repeat_interleave(
            torch.arange(num_seqs, device=device), lens
        )
        within_pos = (
            torch.arange(total_k, device=device)
            - cu_seqlens_k[seq_ids].to(torch.long)
        )

    k_bf16 = _dequant_gather_kv(
        key_cache, block_table, seq_ids, within_pos, k_scale, block_size
    )
    v_bf16 = _dequant_gather_kv(
        value_cache, block_table, seq_ids, within_pos, v_scale, block_size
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
