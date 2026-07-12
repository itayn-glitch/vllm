#!/usr/bin/env python3
"""M1: correctness (vs fp32 oracle) + op-level timing of the split-KV Triton kernel
vs the incumbent M7 flash-global, at the production small-q shape."""
import sys, math, json, zlib, argparse
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
sys.path.insert(0, "/opt/dlami/nvme/smallq")
import torch
from m7bench import make_case, run, SCALE, H, HK, D, PAGE
from flash_attn_interface import _flash_attn_forward
from smallq_triton import smallq_attn

GQA = H // HK


def oracle(c):
    b = len(c["qlens"])
    o = torch.empty(sum(c["qlens"]), H, D, dtype=torch.float32, device="cuda")
    KSCALE, VSCALE = 1.19, 0.83
    for i in range(b):
        ql, kl = c["qlens"][i], c["ctxs"][i]
        q0 = int(c["cu"][i].item())
        blocks = c["bt"][i, : math.ceil(kl / PAGE)].long()
        kk = c["kc"][blocks].to(torch.bfloat16).float().reshape(-1, HK, D)[:kl]
        vv = c["vc"][blocks].to(torch.bfloat16).float().reshape(-1, HK, D)[:kl]
        qi = c["q"][q0:q0 + ql].float()
        for h in range(H):
            hk = h // GQA
            scores = (qi[:, h] @ kk[:, hk].T) * SCALE * KSCALE
            pos = torch.arange(kl, device=scores.device)[None, :]
            lim = (kl - ql + torch.arange(ql, device=scores.device) + 1)[:, None]
            scores = scores.masked_fill(pos >= lim, float("-inf"))
            p = torch.softmax(scores, dim=-1)
            o[q0:q0 + ql, h] = (p @ vv[:, hk]) * VSCALE
    return o


def bench(fn, iters=50, warmup=10):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    ts.sort()
    return ts[len(ts) // 2], ts[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=int, default=8)
    ap.add_argument("--bm", type=int, default=64)
    ap.add_argument("--shapes", default="55:9600:1,32:9600:1,256:9600:1,55:9600:4")
    args = ap.parse_args()
    res = {}
    for spec in args.shapes.split(","):
        q, ctx, bb = map(int, spec.split(":"))
        key = f"q{q}_c{ctx}_b{bb}"
        c = make_case(q, ctx, bb, seed=zlib.crc32(key.encode()) % (2**31))
        ref = oracle(c)

        # incumbent = DEPLOYED v5.3.1 default (num_splits=1 for all q)
        prod_sp = 1
        oi = run(_flash_attn_forward, c, prod_sp).clone().float()
        di = (oi - ref).abs()

        sp_arg = None if args.splits == 0 else args.splits
        # mine
        out = torch.empty_like(c["out"])
        smallq_attn(c["q"], c["kc"], c["vc"], out, c["cu"], c["seqused_k"], c["bt"],
                    c["kd"], c["vd"], SCALE, c["max_q"], n_splits=sp_arg, BM=args.bm)
        om = out.float()
        dm = (om - ref).abs()
        nan = int(torch.isnan(om).sum() + torch.isinf(om).sum())

        t_inc, min_inc = bench(lambda: run(_flash_attn_forward, c, prod_sp))
        t_mine, min_mine = bench(lambda: smallq_attn(
            c["q"], c["kc"], c["vc"], out, c["cu"], c["seqused_k"], c["bt"],
            c["kd"], c["vd"], SCALE, c["max_q"], n_splits=sp_arg, BM=args.bm))

        res[key] = dict(
            inc_us=t_inc, mine_us=t_mine, speedup=t_inc / t_mine,
            inc_err_max=di.max().item(), mine_err_max=dm.max().item(),
            mine_err_mean=dm.mean().item(), nan=nan)
        print(f"{key:14s} inc={t_inc:8.1f}us mine={t_mine:8.1f}us  "
              f"speedup={t_inc/t_mine:5.2f}x | err mine max={dm.max().item():.2e} "
              f"mean={dm.mean().item():.2e} (inc max={di.max().item():.2e}) nan={nan}")
        del c; torch.cuda.empty_cache()
    json.dump(res, open("/opt/dlami/nvme/smallq/out/m1_test.json", "w"), indent=1)
    print("M1_TEST_DONE")


if __name__ == "__main__":
    main()
