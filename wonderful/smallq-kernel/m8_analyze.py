#!/usr/bin/env python3
"""M8 c20 noise-floor analysis: per-arm distributions of tok/s, RPS, total_p50,
ttfs_p50 over 6 cells/arm (2 boots x 3 reps). aa (MAX_VOL=0) vs base = pure noise
floor; vg vs base = the shipped config's true c20 effect."""
import json, glob, statistics as st
B="/opt/dlami/nvme/smallq/bench8"
arms={}
for f in sorted(glob.glob(B+"/c20_*_*.json")):
    name=f.split("/")[-1][:-5]  # c20_arm_boot_rep
    _,arm,bi,rep=name.split("_")
    d=json.load(open(f))
    r=[x for x in d["rungs"] if x["c"]==20][0]
    arms.setdefault(arm,[]).append(dict(
        tok=r["out_tok_s"], rps=r["rps"], tot=r["total_p50"]*1000,
        ttfs=r["ttfs_p50"]*1000, ttfs95=r["ttfs_p95"]*1000, fail=r["fail"]))
for arm in ("base","aa","vg"):
    rows=arms.get(arm,[])
    if not rows: print(arm,"MISSING"); continue
    for k in ("tok","rps","tot","ttfs","ttfs95"):
        v=[r[k] for r in rows]
        print(f"{arm:4s} {k:6s} n={len(v)} med={st.median(v):8.1f} min={min(v):8.1f} max={max(v):8.1f}")
    print(f"{arm:4s} fails={sum(r['fail'] for r in rows)}")
print("== deltas vs base (medians) ==")
for arm in ("aa","vg"):
    if arm not in arms or "base" not in arms: continue
    for k in ("tok","rps","tot","ttfs"):
        a=st.median([r[k] for r in arms[arm]]); b=st.median([r[k] for r in arms["base"]])
        print(f"{arm} {k}: {a:.1f} vs {b:.1f} = {100*(a-b)/b:+.2f}%")
