#!/usr/bin/env python3
"""Route-filtered teacher re-score (review item 1).
Predicate mapping (verified): collection ran b=1 per prompt, chunk size >=2048;
short prompts (63-245 tok) = ONE launch with q=L in [32,256), vol=L <= 65536 -> ROUTED;
long-context prompts (7912-7950 tok) = chunks all >256 -> EXCLUDED.
So routed positions == all scored positions of the 36 non-long prompts.
Computes top1/KL/flips for triton + armA(bf16) on ROUTED and EXCLUDED subsets.
"""
import json, os, sys
import numpy as np
ROOT = sys.argv[1] if len(sys.argv) > 1 else "/opt/dlami/nvme/smallq/tsmatrix"
prompts = [json.loads(l) for l in open(os.path.join(ROOT, "teacher", "prompts.jsonl"))]

def score(arm, subset):
    pos = agree = f05 = f2 = 0
    kls = []
    percat = {}
    for p in prompts:
        if subset == "routed" and p["category"] == "long_context":
            continue
        if subset == "excluded" and p["category"] != "long_context":
            continue
        pid = p["id"]
        t = np.load(os.path.join(ROOT, "teacher", f"{pid}.npz"))
        a = np.load(os.path.join(ROOT, arm, f"{pid}.npz"))
        base_len = len(p["token_ids"]); full_len = len(t["token_ids"]); w = int(t["window"])
        start_full = max(full_len - w, 0)
        lo = max(base_len - 256, start_full) - start_full
        t_arg, a_arg = t["argmax"][lo:], a["argmax"][lo:]
        t_marg = t["margin"][lo:]
        tp = np.exp(t["top_logits"][lo:] - t["logsumexp"][lo:][:, None])
        ap = np.exp(a["at_teacher_logits"][lo:] - a["logsumexp"][lo:][:, None])
        t_tail = np.clip(1.0 - tp.sum(1), 1e-12, 1.0)
        a_tail = np.clip(1.0 - ap.sum(1), 1e-12, 1.0)
        kl = (tp * (np.log(tp) - np.log(np.clip(ap, 1e-30, 1.0)))).sum(1) \
             + t_tail * (np.log(t_tail) - np.log(a_tail))
        ag = (t_arg == a_arg)
        n = len(t_arg)
        pos += n; agree += int(ag.sum()); kls.extend(kl.tolist())
        dm = t_marg[~ag]
        f05 += int((dm > 0.5).sum()); f2 += int((dm > 2.0).sum())
        c = percat.setdefault(p["category"], [0, 0])
        c[0] += n; c[1] += int(ag.sum())
    kls = np.array(kls)
    return dict(pos=pos, top1=agree / max(pos, 1), kl_mean=float(kls.mean()),
                f05=f05, f2=f2,
                percat={k: (v[1] / v[0], v[0]) for k, v in percat.items()})

for subset in ("routed", "excluded"):
    r_t = score("triton", subset)
    r_a = score("armA", subset)
    print(f"== {subset.upper()} ({r_t['pos']} positions) ==")
    print(f"  triton    top1={r_t['top1']:.4f} kl={r_t['kl_mean']:.4f} fl05={r_t['f05']} fl2={r_t['f2']}")
    print(f"  bf16(M6)  top1={r_a['top1']:.4f} kl={r_a['kl_mean']:.4f} fl05={r_a['f05']} fl2={r_a['f2']}")
    print(f"  DELTA_top1 = {r_a['top1']-r_t['top1']:+.4f}")
    for cat in sorted(r_a["percat"]):
        ta, na = r_a["percat"][cat]; tt, _ = r_t["percat"][cat]
        print(f"    {cat:14s} triton={tt:.4f} bf16={ta:.4f} delta={ta-tt:+.4f} (n={na})")
print("RESCORE_DONE")
