#!/usr/bin/env python3
"""M10c: mixed-ragged op parity for the fused kernel (bf16-QK + fp8 paged K/V).
Prod c10 launch shapes; oracle = M6 bf16-math (fp32). Descales passed -> interface
folds them (per-tensor exact). Gate: err bf16-class (~1e-4), 0 nan, vs incumbent."""
import sys, math, zlib
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
sys.path.insert(0, "/opt/dlami/nvme/smallq/fa4k")
import torch
from m7bench import SCALE, H, HK, D, PAGE, KSCALE, VSCALE, QSCALE
from flash_attn_interface import _flash_attn_forward
from flash_attn.cute.interface import _flash_attn_fwd
GQA = H // HK

def make_mixed(qlens, ctxs, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    b = len(qlens)
    bp = [math.ceil(c / PAGE) for c in ctxs]; tot = sum(bp) + 8
    kc = (torch.randn(tot, PAGE, HK, D, generator=g) * 0.7).clamp(-8, 8).to(torch.float8_e4m3fn).cuda()
    vc = (torch.randn(tot, PAGE, HK, D, generator=g) * 0.7).clamp(-8, 8).to(torch.float8_e4m3fn).cuda()
    bt = torch.zeros(b, max(bp), dtype=torch.int32); perm = torch.randperm(tot, generator=g); off = 0
    for i, nb in enumerate(bp): bt[i, :nb] = perm[off:off + nb]; off += nb
    tq = sum(qlens)
    qf = ((torch.randn(tq, H, D, generator=g) * 0.5) / QSCALE).clamp(-448, 448).to(torch.float8_e4m3fn).cuda()
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(qlens), 0)), dtype=torch.int32, device="cuda")
    sk = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    kd = torch.full((b, HK), KSCALE, dtype=torch.float32, device="cuda")
    vd = torch.full((b, HK), VSCALE, dtype=torch.float32, device="cuda")
    return dict(qf=qf, q_bf16=qf.to(torch.bfloat16) * QSCALE, kc=kc, vc=vc, cu=cu, sk=sk,
                bt=bt.cuda(), kd=kd, vd=vd, qlens=qlens, ctxs=ctxs, max_q=max(qlens), max_k=max(ctxs))

def oracle(c):
    o = torch.empty(sum(c["qlens"]), H, D, dtype=torch.float32, device="cuda")
    for i in range(len(c["qlens"])):
        ql, kl = c["qlens"][i], c["ctxs"][i]; q0 = int(c["cu"][i].item())
        blk = c["bt"][i, :math.ceil(kl / PAGE)].long()
        kk = (c["kc"][blk].to(torch.bfloat16) * KSCALE).float().reshape(-1, HK, D)[:kl]
        vv = (c["vc"][blk].to(torch.bfloat16) * VSCALE).float().reshape(-1, HK, D)[:kl]
        qi = c["q_bf16"][q0:q0 + ql].float()
        for h in range(H):
            hk = h // GQA
            s = (qi[:, h] @ kk[:, hk].T) * SCALE
            pos = torch.arange(kl, device="cuda")[None, :]
            lim = (kl - ql + torch.arange(ql, device="cuda") + 1)[:, None]
            o[q0:q0 + ql, h] = torch.softmax(s.masked_fill(pos >= lim, float("-inf")), -1) @ vv[:, hk]
    return o

def bench(fn, it=30, wu=8):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(wu): fn()
    torch.cuda.synchronize(); ts = []
    for _ in range(it):
        s.record(); fn(); e.record(); torch.cuda.synchronize(); ts.append(s.elapsed_time(e) * 1000)
    ts.sort(); return ts[len(ts) // 2]

cases = [("mixed_9x5_1x55", [5]*9 + [55], [9600]*10),
         ("mixed_ragged", [5,5,5,3,5,5,1,5,5,55], [4300,9600,12000,9600,17400,9600,8000,9600,24500,9600]),
         ("mixed_2pref", [5]*8 + [55,120], [9600]*10)]
for name, qlens, ctxs in cases:
    c = make_mixed(qlens, ctxs, zlib.crc32(name.encode()) % (2**31))
    ref = oracle(c)
    def fused(sp=4):
        o, _ = _flash_attn_fwd(c["q_bf16"], c["kc"], c["vc"], cu_seqlens_q=c["cu"],
            max_seqlen_q=c["max_q"], max_seqlen_k=c["max_k"], seqused_k=c["sk"], page_table=c["bt"],
            softmax_scale=SCALE, causal=True, num_splits=sp, k_descale=c["kd"], v_descale=c["vd"])
        return o
    o = fused().float(); d = (o - ref).abs(); nan = int(torch.isnan(o).sum() + torch.isinf(o).sum())
    t = bench(lambda: fused())
    cls = "bf16-OK" if d.max().item() < 3e-4 else "FAIL"
    print(f"{name:16s} fused={t:7.1f}us | err_max fused={d.max().item():.1e} mean={d.mean().item():.1e} nan={nan} -> {cls}")
print("M10C_DONE")
