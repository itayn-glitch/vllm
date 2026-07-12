#!/usr/bin/env python3
"""Baseline-denominated 3-seed A/B table: smallq (candidate) vs base (v531, SMALLQ off)."""
import json, statistics as st
B = "/opt/dlami/nvme/smallq/bench"

def get(arm, prof, sd, c, key):
    d = json.load(open(f"{B}/{arm}/{prof}_seed{sd}.json"))
    for r in d["rungs"]:
        if r["c"] == c:
            return r[key]

hdr = f"{'prof':5} {'c':>3} {'metric':>10} |  SQ s0/s1/s2            |  Base s0/s1/s2           | medSQ  medBase  delta%"
print(hdr)
for prof in ("warm", "cold"):
    for c in (1, 8, 20):
        for key in ("ttfs_p50", "total_p50", "ttft_p50"):
            a = [get("smallq", prof, s, c, key) * 1000 for s in (0, 1, 2)]
            b = [get("base", prof, s, c, key) * 1000 for s in (0, 1, 2)]
            ma, mb = st.median(a), st.median(b)
            print(f"{prof:5} {c:>3} {key:>10} | {a[0]:7.1f} {a[1]:7.1f} {a[2]:7.1f} | {b[0]:7.1f} {b[1]:7.1f} {b[2]:7.1f} | {ma:7.1f} {mb:7.1f} {100*(ma-mb)/mb:+6.2f}%")
        pa = [get("smallq", prof, s, c, "ttfs_p50") for s in (0, 1, 2)]
        pb = [get("base", prof, s, c, "ttfs_p50") for s in (0, 1, 2)]
        pd = [100 * (x - y) / y for x, y in zip(pa, pb)]
        print("      paired ttfs_p50 deltas per-seed: " + " ".join("%+.2f%%" % v for v in pd))
for arm in ("smallq", "base"):
    f = 0
    for prof in ("warm", "cold"):
        for sd in (0, 1, 2):
            d = json.load(open(f"{B}/{arm}/{prof}_seed{sd}.json"))
            f += sum(r["fail"] for r in d["rungs"])
    print(arm, "warm+cold total fails:", f)
# tool
for arm in ("smallq", "base"):
    for t in ("tool_c8", "tool_c1"):
        try:
            d = json.load(open(f"{B}/{arm}/{t}.json"))
            print(arm, t, {k: d[k] for k in d if k in ("ttft_p50_all","ttft_p50_tool","non200","tool_reqs","toolcall_ok","total","ok","fail")})
        except Exception as e:
            print(arm, t, "ERR", e)
