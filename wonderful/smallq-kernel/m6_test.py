#!/usr/bin/env python3
"""M6 op-gate: bf16-dequant variant (gather/dequant + FA4 uniform-bf16 varlen
split-KV) vs incumbent split-1 and vs the fp8 direct-paged ceiling. Exact prod
contract, fp32 oracle (expect ~1e-4-class error for bf16 mode — M7 class).
Env SMALLQ_MODE selects the module mode (module reads it at import)."""
import sys, math, json, zlib, os
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
sys.path.insert(0, "/opt/dlami/nvme/v6build/ctx531/fa4")
sys.path.insert(0, "/opt/dlami/nvme/smallq/ops")   # smallq_global_prefill.py copied here
import torch
from m7bench import make_case, run, SCALE, H, HK, D, PAGE, KSCALE, VSCALE, QSCALE
from flash_attn_interface import _flash_attn_forward
import smallq_global_prefill as SQ

GQA = H // HK


def oracle_from(qb, c):
    o = torch.empty(sum(c["qlens"]), H, D, dtype=torch.float32, device="cuda")
    for i in range(len(c["qlens"])):
        ql, kl = c["qlens"][i], c["ctxs"][i]
        q0 = int(c["cu"][i].item())
        blocks = c["bt"][i, : math.ceil(kl / PAGE)].long()
        kk = c["kc"][blocks].to(torch.bfloat16).float().reshape(-1, HK, D)[:kl]
        vv = c["vc"][blocks].to(torch.bfloat16).float().reshape(-1, HK, D)[:kl]
        qi = qb[q0:q0 + ql].float()
        for h in range(H):
            hk = h // GQA
            s = (qi[:, h] @ kk[:, hk].T) * SCALE * KSCALE
            pos = torch.arange(kl, device="cuda")[None, :]
            lim = (kl - ql + torch.arange(ql, device="cuda") + 1)[:, None]
            s = s.masked_fill(pos >= lim, float("-inf"))
            o[q0:q0 + ql, h] = (torch.softmax(s, -1) @ vv[:, hk]) * VSCALE
    return o


def bench(fn, it=40, wu=10):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(wu):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


def make_mixed(qlens, ctxs, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    b = len(qlens)
    blocks_per = [math.ceil(cc / PAGE) for cc in ctxs]
    tot = sum(blocks_per) + 8
    kc = (torch.randn(tot, PAGE, HK, D, generator=g) * 0.7).clamp(-8, 8).to(torch.float8_e4m3fn).cuda()
    vc = (torch.randn(tot, PAGE, HK, D, generator=g) * 0.7).clamp(-8, 8).to(torch.float8_e4m3fn).cuda()
    maxb = max(blocks_per)
    bt = torch.zeros(b, maxb, dtype=torch.int32)
    perm = torch.randperm(tot, generator=g); off = 0
    for i, nb in enumerate(blocks_per):
        bt[i, :nb] = perm[off:off + nb]; off += nb
    bt = bt.cuda()
    tq = sum(qlens)
    q = (torch.randn(tq, H, D, generator=g) * 0.5).to(torch.bfloat16).cuda()
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(qlens), 0)), dtype=torch.int32, device="cuda")
    sk = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    kd = torch.full((b, HK), KSCALE, dtype=torch.float32, device="cuda")
    vd = torch.full((b, HK), VSCALE, dtype=torch.float32, device="cuda")
    out = torch.empty(tq, H, D, dtype=torch.bfloat16, device="cuda")
    return dict(q=q, kc=kc, vc=vc, out=out, cu=cu, seqused_k=sk, bt=bt, kd=kd,
                vd=vd, max_q=max(qlens), max_k=max(ctxs), qlens=qlens, ctxs=ctxs)


def main():
    print("MODE:", SQ._MODE)
    res = {}
    cases = [("q55_c9600_b1", None, (55, 9600, 1)),
             ("q32_c9600_b1", None, (32, 9600, 1)),
             ("q256_c9600_b1", None, (256, 9600, 1)),
             ("mixed_9x5_1x55", ([5]*9+[55], [9600]*10), None),
             ("mixed_ragged", ([5,5,5,3,5,5,1,5,5,55],
                               [4300,9600,12000,9600,17400,9600,8000,9600,24500,9600]), None)]
    for key, mixed, uni in cases:
        if uni:
            q, ctx, bb = uni
            c = make_case(q, ctx, bb, seed=zlib.crc32(key.encode()) % (2**31))
        else:
            c = make_mixed(mixed[0], mixed[1], seed=zlib.crc32(key.encode()) % (2**31))
        b = len(c["qlens"])
        q_fp8 = (c["q"].float() / QSCALE).clamp(-448, 448).to(torch.float8_e4m3fn)
        q_deq = q_fp8.to(torch.bfloat16) * QSCALE
        ref = oracle_from(q_deq, c)
        qd = torch.full((b, HK), QSCALE, dtype=torch.float32, device="cuda")

        def inc():
            cq = dict(c); cq["q"] = q_fp8.to(torch.bfloat16) * QSCALE
            return run(_flash_attn_forward, cq, 1)
        oi = inc().clone().float()
        di = (oi - ref).abs()
        t_inc = bench(inc)

        out = torch.empty_like(c["out"])
        def mine():
            SQ.smallq_global_prefill_attention(
                query=q_fp8, key_cache=c["kc"], value_cache=c["vc"], out=out,
                cu_seqlens_q=c["cu"], max_seqlen_q=c["max_q"], max_seqlen_k=c["max_k"],
                seqused_k=c["seqused_k"], block_table=c["bt"],
                q_descale=qd, k_descale=c["kd"], v_descale=c["vd"],
                softmax_scale=SCALE,
                q_scale_float=QSCALE, k_scale_float=KSCALE, v_scale_float=VSCALE)
        mine()
        om = out.float()
        dm = (om - ref).abs()
        nan = int(torch.isnan(om).sum() + torch.isinf(om).sum())
        t = bench(mine, it=30, wu=8)
        res[key] = dict(inc_us=t_inc, mine_us=t, speedup=t_inc / t,
                        inc_err=di.max().item(), mine_err=dm.max().item(), nan=nan)
        print(f"{key:16s} inc={t_inc:7.1f}us mine={t:7.1f}us {t_inc/t:5.2f}x  "
              f"err inc={di.max().item():.1e} mine={dm.max().item():.1e} nan={nan}")
        del c; torch.cuda.empty_cache()
    json.dump(res, open(f"/opt/dlami/nvme/smallq/out/m6_test_{SQ._MODE}.json", "w"), indent=1)
    print("M6_TEST_DONE")


if __name__ == "__main__":
    main()
