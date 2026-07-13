#!/usr/bin/env python3
"""Routed KL-tail + confident-flip breakdown for fp8 AND bf16 vs incumbent,
over EXACTLY the production predicate positions (routed = all non-long prompts).
armdir passed per arm."""
import json, os, sys
import numpy as np
TS="/opt/dlami/nvme/smallq"
prompts=[json.loads(l) for l in open(TS+"/tsmatrix/teacher/prompts.jsonl")]

def rows(armdir):
    kls=[]; f2_by={}; pos_by={}; tool_routed=0; tool_total=0
    agree=pos=f05=f2=0
    for p in prompts:
        routed = p["category"]!="long_context"
        if p["category"]=="tool_call": tool_total+=1
        pid=p["id"]
        t=np.load(TS+"/tsmatrix/teacher/%s.npz"%pid)
        a=np.load(os.path.join(armdir,"%s.npz"%pid))
        base=len(p["token_ids"]); full=len(t["token_ids"]); w=int(t["window"])
        sf=max(full-w,0); lo=max(base-256,sf)-sf
        t_arg,a_arg=t["argmax"][lo:],a["argmax"][lo:]; t_marg=t["margin"][lo:]
        tp=np.exp(t["top_logits"][lo:]-t["logsumexp"][lo:][:,None])
        ap=np.exp(a["at_teacher_logits"][lo:]-a["logsumexp"][lo:][:,None])
        tt=np.clip(1-tp.sum(1),1e-12,1); at=np.clip(1-ap.sum(1),1e-12,1)
        kl=(tp*(np.log(tp)-np.log(np.clip(ap,1e-30,1)))).sum(1)+tt*(np.log(tt)-np.log(at))
        if not routed: continue
        if p["category"]=="tool_call": tool_routed+=1
        ag=(t_arg==a_arg); n=len(t_arg)
        pos+=n; agree+=int(ag.sum()); kls.extend(kl.tolist())
        dm=t_marg[~ag]; f05+=int((dm>0.5).sum()); f2n=int((dm>2).sum()); f2+=f2n
        f2_by[p["category"]]=f2_by.get(p["category"],0)+f2n
        pos_by[p["category"]]=pos_by.get(p["category"],0)+n
    kls=np.array(kls)
    return dict(pos=pos,top1=agree/pos,kl_mean=float(kls.mean()),
        kl_p95=float(np.percentile(kls,95)),kl_p99=float(np.percentile(kls,99)),
        kl_max=float(kls.max()),f05=f05,f2=f2,f2_by=f2_by,
        tool_routed=tool_routed,tool_total=tool_total)

inc=rows(TS+"/tsmatrix/triton")
fp8=rows(TS+"/ts_smallq")
bf16=rows(TS+"/tsmatrix/armA")  # armA in tsmatrix = bf16 M6 collection
print("ROUTED positions:",inc["pos"],"| tool_call routed/total:",fp8["tool_routed"],"/",fp8["tool_total"])
for nm,r in (("incumbent",inc),("bf16-vg",bf16),("fp8-vg",fp8)):
    print(f"{nm:10s} top1={r['top1']:.4f} kl_mean={r['kl_mean']:.4f} kl_p95={r['kl_p95']:.3f} kl_p99={r['kl_p99']:.3f} kl_max={r['kl_max']:.2f} fl>0.5={r['f05']} fl>2={r['f2']}")
print("--- routed confident-flip (>2nat) delta vs incumbent, by category ---")
for cat in sorted(inc["f2_by"]):
    print(f"  {cat:14s} inc={inc['f2_by'].get(cat,0):3d}  bf16={bf16['f2_by'].get(cat,0):3d} ({bf16['f2_by'].get(cat,0)-inc['f2_by'].get(cat,0):+d})  fp8={fp8['f2_by'].get(cat,0):3d} ({fp8['f2_by'].get(cat,0)-inc['f2_by'].get(cat,0):+d})")
