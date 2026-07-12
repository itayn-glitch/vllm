#!/usr/bin/env python3
"""Config sweep for the split-KV kernel on the money shape (q55/c9600/b1) and q32."""
import sys, math, zlib, itertools, json
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
sys.path.insert(0, "/opt/dlami/nvme/smallq")
import torch
from m7bench import make_case, run, SCALE
from flash_attn_interface import _flash_attn_forward
from smallq_triton import smallq_attn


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
    return ts[len(ts) // 2]


shapes = [(55, 9600, 1), (32, 9600, 1)]
splits_opts = [4, 8, 12, 16, 24, 32]
bn_opts = [32, 64, 128]
stages_opts = [1, 2, 3]
warps_opts = [4, 8]

for (q, ctx, bb) in shapes:
    key = f"q{q}_c{ctx}_b{bb}"
    c = make_case(q, ctx, bb, seed=zlib.crc32(key.encode()) % (2**31))
    inc = bench(lambda: run(_flash_attn_forward, c, 1))
    print(f"\n=== {key}  incumbent(split1)={inc:.1f}us ===")
    best = (None, 1e9)
    out = torch.empty_like(c["out"])
    for sp, bn, st, wp in itertools.product(splits_opts, bn_opts, stages_opts, warps_opts):
        # smem guard: K+V tiles = 2 * bn * D * 2 bytes * stages + q(BM*D*2)
        if 2 * bn * 512 * 2 * st + 64 * 512 * 2 > 232000:
            continue
        try:
            f = lambda: smallq_attn(c["q"], c["kc"], c["vc"], out, c["cu"], c["seqused_k"],
                                    c["bt"], c["kd"], c["vd"], SCALE, c["max_q"],
                                    n_splits=sp, BM=64, BN=bn, num_stages=st, num_warps=wp)
            t = bench(f, iters=30, warmup=8)
        except Exception as ex:
            continue
        tag = f"sp{sp}_bn{bn}_st{st}_w{wp}"
        if t < best[1]:
            best = (tag, t)
        if t < inc:
            print(f"  {tag:18s} {t:7.1f}us  {inc/t:.2f}x")
    print(f"  BEST {key}: {best[0]} {best[1]:.1f}us = {inc/best[1]:.2f}x")
print("SWEEP_DONE")
