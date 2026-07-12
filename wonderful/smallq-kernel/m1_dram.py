# Confirm pass1 is load-traffic-bound vs compute-bound: measure DRAM read bytes via
# torch profiler-free proxy — compare pass1 time when we FORCE 1 split (no redundancy change,
# just per-CTA KV range) vs the theoretical. Also test: does packing 2 heads (M=2*BM_q) help?
import sys, zlib
sys.path.insert(0,"/opt/dlami/nvme/m7exp"); sys.path.insert(0,"/opt/dlami/nvme/smallq")
import torch
from m7bench import make_case, run, SCALE, H, HK, D, PAGE
from smallq_triton import smallq_attn
def bench(fn,it=40,wu=10):
    s,e=torch.cuda.Event(True),torch.cuda.Event(True)
    for _ in range(wu): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(it):
        s.record();fn();e.record();torch.cuda.synchronize();ts.append(s.elapsed_time(e)*1000)
    ts.sort();return ts[len(ts)//2]
c=make_case(55,9600,1,seed=zlib.crc32(b"q55_c9600_b1")%(2**31))
out=torch.empty_like(c["out"])
# useful KV = 39MB. Unpacked reads it H/HK=8x (each of 8 q-heads in a group). 
# If pass1 were pure DRAM-bound at HBM peak 3.35TB/s: 8*39MB/3.35e12 = 93us. We measure ~365us.
# => pass1 is ~4x off even the 8x-redundant DRAM bound => NOT purely load-bound; compute/latency matters.
for sp in [4,8]:
    t=bench(lambda: smallq_attn(c["q"],c["kc"],c["vc"],out,c["cu"],c["seqused_k"],c["bt"],c["kd"],c["vd"],SCALE,c["max_q"],n_splits=sp,BM=64,BN=64))
    redund=8*39.0  # MB, 8x head redundancy
    print(f"sp{sp}: {t:.1f}us  8x-redundant-DRAM-bound={redund/3.35e6*1e9*1e-3:.0f}us  ratio={t/(redund/3.35e6*1e9*1e-3):.1f}x-off")
