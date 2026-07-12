#!/usr/bin/env python3
"""M1 prototype: dedicated small-q split-KV global-attention kernel (Triton).

Target shape: q in [32,256), ctx ~9.6k, head_dim D=512, GQA H=32/HK=4, page=16,
fp8_e4m3 per-tensor paged KV, bf16 q, causal. Exact production contract (m7bench).

Design (candidate a from the lane brief): parallelize over the KV range across many
CTAs (split-KV) to fill the idle SMs that M0 proved exist at b=1 (b4==b1 wallclock),
dequant fp8->bf16 in-register, real 2-pass LSE combine. NOT the M7 split path
(measured +28% flat tax); a lean purpose-built combine.

Pass 1 grid = (b, H, n_qtiles, n_splits): each CTA does flash over its KV slice for
one head + q-tile, writes unnormalized O_s [BLOCK_M,D] fp32, m_s, l_s to scratch.
Pass 2 grid = (b, H, n_qtiles): LSE-merge the n_splits partials -> bf16 output.
"""
import math
import torch
import triton
import triton.language as tl

H, HK, D, PAGE = 32, 4, 512, 16
GQA = H // HK


@triton.jit
def _splitkv_pass1(
    q_ptr,                      # [tq, H, D] bf16
    kc_ptr, vc_ptr,             # [n_blocks, PAGE, HK, D] fp8
    bt_ptr,                     # [b, max_blocks] int32
    cu_ptr,                     # [b+1] int32
    seqused_ptr,                # [b] int32
    kd_ptr, vd_ptr,             # [b, HK] fp32
    o_s_ptr, m_s_ptr, l_s_ptr,  # partials: [b,H,n_qt,n_sp,BM,D], [b,H,n_qt,n_sp,BM]
    scale,
    bt_stride_b,
    max_q,
    n_splits,
    n_qtiles,
    BM: tl.constexpr, BN: tl.constexpr, D_C: tl.constexpr, PAGE_C: tl.constexpr,
    H_C: tl.constexpr, HK_C: tl.constexpr, GQA_C: tl.constexpr,
):
    seq = tl.program_id(0)
    h = tl.program_id(1)
    lin = tl.program_id(2)          # qtile * n_splits + split
    qt = lin // n_splits
    sp = lin % n_splits
    kvh = h // GQA_C

    q_start = tl.load(cu_ptr + seq)
    q_end = tl.load(cu_ptr + seq + 1)
    ql = q_end - q_start
    kl = tl.load(seqused_ptr + seq)

    row0 = qt * BM
    rows = row0 + tl.arange(0, BM)          # q row idx within seq
    row_valid = rows < ql

    # causal limit per row: attends keys [0, kl - ql + row] inclusive
    causal_lim = kl - ql + rows + 1         # exclusive upper bound

    # this split's key range (page-aligned so each split owns whole pages)
    n_pages = (kl + PAGE_C - 1) // PAGE_C
    pages_per_split = (n_pages + n_splits - 1) // n_splits
    page_lo = sp * pages_per_split
    page_hi = tl.minimum(page_lo + pages_per_split, n_pages)
    k_lo = page_lo * PAGE_C

    kdesc = tl.load(kd_ptr + seq * HK_C + kvh).to(tl.float32)
    vdesc = tl.load(vd_ptr + seq * HK_C + kvh).to(tl.float32)
    qk_scale = scale * kdesc

    d_idx = tl.arange(0, D_C)
    # load q tile [BM, D] bf16 (keep bf16 for tensor-core dot)
    q_off = (q_start + rows)[:, None] * (H_C * D_C) + h * D_C + d_idx[None, :]
    q = tl.load(q_ptr + q_off, mask=row_valid[:, None], other=0.0)  # bf16

    m_i = tl.full((BM,), -float("inf"), tl.float32)
    l_i = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D_C), tl.float32)

    n_iter = (page_hi - page_lo + (BN // PAGE_C) - 1) // (BN // PAGE_C)
    nrange = tl.arange(0, BN)
    for it in range(0, n_iter):
        kt0 = page_lo * PAGE_C + it * BN          # first key of this tile
        kpos = kt0 + nrange                        # [BN]
        pg = kpos // PAGE_C
        inpg = kpos % PAGE_C
        pg_valid = pg < page_hi
        blk = tl.load(bt_ptr + seq * bt_stride_b + pg, mask=pg_valid, other=0)
        kv_off = blk[:, None] * (PAGE_C * HK_C * D_C) + inpg[:, None] * (HK_C * D_C) \
                 + kvh * D_C + d_idx[None, :]
        kmask = pg_valid[:, None]
        k = tl.load(kc_ptr + kv_off, mask=kmask, other=0.0).to(tl.bfloat16)  # [BN, D]
        v = tl.load(vc_ptr + kv_off, mask=kmask, other=0.0).to(tl.bfloat16)  # [BN, D]

        # scores [BM, BN] via bf16 tensor cores, fp32 accum
        s = tl.dot(q, tl.trans(k)) * qk_scale
        valid = (kpos[None, :] < kl) & (kpos[None, :] < causal_lim[:, None]) & row_valid[:, None]
        s = tl.where(valid, s, -float("inf"))

        m_new = tl.maximum(m_i, tl.max(s, 1))
        alpha = tl.exp(m_i - m_new)
        p = tl.exp(s - m_new[:, None])
        p = tl.where(valid, p, 0.0)
        l_i = l_i * alpha + tl.sum(p, 1)
        acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), v)
        m_i = m_new

    acc = acc * vdesc
    # store unnormalized partial
    base = ((seq * H_C + h) * n_qtiles + qt) * n_splits + sp
    o_off = base * (BM * D_C) + tl.arange(0, BM)[:, None] * D_C + d_idx[None, :]
    ml_off = base * BM + tl.arange(0, BM)
    tl.store(o_s_ptr + o_off, acc.to(tl.bfloat16), mask=row_valid[:, None])
    tl.store(m_s_ptr + ml_off, m_i, mask=row_valid)
    tl.store(l_s_ptr + ml_off, l_i, mask=row_valid)


@triton.jit
def _splitkv_pass2(
    o_s_ptr, m_s_ptr, l_s_ptr,
    cu_ptr,
    out_ptr,                     # [tq, H, D] bf16
    n_splits, n_qtiles,
    BM: tl.constexpr, D_C: tl.constexpr, H_C: tl.constexpr,
):
    seq = tl.program_id(0)
    h = tl.program_id(1)
    qt = tl.program_id(2)
    q_start = tl.load(cu_ptr + seq)
    ql = tl.load(cu_ptr + seq + 1) - q_start
    rows = qt * BM + tl.arange(0, BM)
    row_valid = rows < ql
    d_idx = tl.arange(0, D_C)

    m = tl.full((BM,), -float("inf"), tl.float32)
    l = tl.zeros((BM,), tl.float32)
    acc = tl.zeros((BM, D_C), tl.float32)
    base0 = ((seq * H_C + h) * n_qtiles + qt) * n_splits
    for sp in range(0, n_splits):
        base = base0 + sp
        ml_off = base * BM + tl.arange(0, BM)
        m_s = tl.load(m_s_ptr + ml_off, mask=row_valid, other=-float("inf"))
        l_s = tl.load(l_s_ptr + ml_off, mask=row_valid, other=0.0)
        o_off = base * (BM * D_C) + tl.arange(0, BM)[:, None] * D_C + d_idx[None, :]
        o_s = tl.load(o_s_ptr + o_off, mask=row_valid[:, None], other=0.0).to(tl.float32)
        m_new = tl.maximum(m, m_s)
        alpha = tl.exp(m - m_new)
        beta = tl.exp(m_s - m_new)
        l = l * alpha + l_s * beta
        acc = acc * alpha[:, None] + o_s * beta[:, None]
        m = m_new
    out = acc / l[:, None]
    o_off = (q_start + rows)[:, None] * (H_C * D_C) + h * D_C + d_idx[None, :]
    tl.store(out_ptr + o_off, out.to(tl.bfloat16), mask=row_valid[:, None])


def _pick_splits(b, n_qtiles, target_ctas=264, cap=16):
    base = b * H * n_qtiles
    sp = max(1, min(cap, (target_ctas + base - 1) // base))
    # round down to power of two for clean page division / combine
    p = 1
    while p * 2 <= sp:
        p *= 2
    return p


def smallq_attn(q, kc, vc, out, cu, seqused_k, bt, kd, vd, scale, max_q,
                n_splits=None, BM=64, BN=64, num_stages=1, num_warps=8):
    b = seqused_k.shape[0]
    n_qtiles = (max_q + BM - 1) // BM
    if n_splits is None:
        n_splits = _pick_splits(b, n_qtiles)
    dev = q.device
    o_s = torch.empty((b, H, n_qtiles, n_splits, BM, D), dtype=torch.bfloat16, device=dev)
    m_s = torch.empty((b, H, n_qtiles, n_splits, BM), dtype=torch.float32, device=dev)
    l_s = torch.empty((b, H, n_qtiles, n_splits, BM), dtype=torch.float32, device=dev)
    grid1 = (b, H, n_qtiles * n_splits)
    _splitkv_pass1[grid1](
        q, kc, vc, bt, cu, seqused_k, kd, vd,
        o_s, m_s, l_s, scale, bt.stride(0), max_q, n_splits, n_qtiles,
        BM=BM, BN=BN, D_C=D, PAGE_C=PAGE, H_C=H, HK_C=HK, GQA_C=GQA,
        num_warps=num_warps, num_stages=num_stages,
    )
    grid2 = (b, H, n_qtiles)
    _splitkv_pass2[grid2](
        o_s, m_s, l_s, cu, out, n_splits, n_qtiles,
        BM=BM, D_C=D, H_C=H, num_warps=8,
    )
    return out
