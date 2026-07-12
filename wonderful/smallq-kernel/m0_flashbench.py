#!/usr/bin/env python3
"""M0 baseline microbench repro for the smallq-flash-global lane.
Reproduces the suffix-prefill-decomp DECOMP target: the incumbent M7 flash-global
kernel at the warm-suffix shape (q~55 over 9.6k paged fp8 KV), head-512 folded GQA,
split sweep + q neighbors + ctx scaling. Exact production contract via m7bench harness.

Target to confirm (from DECOMP.md):
  q55/c9600/split1 ~1113us/fire; flat in q 32->256; splits 2-32 WORSE (1.35-1.45ms);
  linear in ctx (c4096 538us, c16384 2027us); eff KV BW ~35GB/s = ~1% of peak.
"""
import sys, json, zlib, os
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
import torch
from m7bench import make_case, run  # exact prod contract
import flash_attn_interface
from flash_attn_interface import _flash_attn_forward
print("EXT:", flash_attn_interface.__file__, file=sys.stderr)
print("torch:", torch.__version__, "dev:", torch.cuda.get_device_name(0), file=sys.stderr)

# (q, ctx, b, splits)
shapes = [
    # split sweep at the target shape
    (55, 9600, 1, 1), (55, 9600, 1, 2), (55, 9600, 1, 4), (55, 9600, 1, 8),
    (55, 9600, 1, 16), (55, 9600, 1, 32),
    # flat-in-q check (all split1)
    (32, 9600, 1, 1), (64, 9600, 1, 1), (96, 9600, 1, 1), (160, 9600, 1, 1), (256, 9600, 1, 1),
    # ctx scaling (split1)
    (55, 4096, 1, 1), (55, 16384, 1, 1), (55, 24576, 1, 1),
    # batched (production mixed step co-batches multiple seqs; but flash fires per prefill-row group)
    (55, 9600, 4, 1),
]
res = {}
for q, ctx, b, sp in shapes:
    key = f"q{q}_c{ctx}_b{b}_sp{sp}"
    c = make_case(q, ctx, b, seed=zlib.crc32(key.encode()) % (2**31))
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(10):
        run(_flash_attn_forward, c, sp)
    torch.cuda.synchronize()
    ts = []
    for _ in range(50):
        s.record(); run(_flash_attn_forward, c, sp); e.record()
        torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)  # us
    ts.sort()
    p50 = ts[len(ts)//2]; mn = ts[0]
    kvmb = ctx * 4 * 512 * 1 * b / 1e6  # HK=4 heads, D=512, 1 byte fp8 (K only; V same -> x2)
    kvmb *= 2  # K + V
    res[key] = {"p50_us": p50, "min_us": mn, "kv_mb": kvmb, "eff_bw_gbs": kvmb/p50*1e3}
    print(f"{key:22s} p50={p50:8.1f}us min={mn:8.1f}us  kv={kvmb:6.0f}MB  eff_bw={kvmb/p50*1e3:6.0f}GB/s")
    del c; torch.cuda.empty_cache()

os.makedirs("/opt/dlami/nvme/smallq/out", exist_ok=True)
json.dump(res, open("/opt/dlami/nvme/smallq/out/m0_flashbench.json", "w"), indent=1)
print("M0_FLASHBENCH_DONE")
