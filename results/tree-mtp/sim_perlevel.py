"""M1b: fixed-per-level-width, dynamic-within-level tree (the true graph-friendly shape).

Graph-compat requirement for the VERIFY pass is only: fixed total query rows q and
fixed per-level node counts; the parent<->child attachment (tree mask = qq_bias) is a
RUNTIME INPUT BUFFER rewritten each step, so it may vary per step under a captured
cuda graph. So the widest graph-legal family is: at each depth l keep exactly W_l nodes,
chosen by best-first cumulative drafter log-prob among the children of the W_{l-1} kept
parents. This adapts WITHIN a level (which parent, which token) but fixes the shape.

Compares three families:
 (A) fixed-topology rank-tree (sim_static.py) — most conservative.
 (B) fixed-per-level-width dynamic (this file) — graph-legal, the shape we would ship.
 (C) total-Q best-first (ceiling sim.py) — variable per-level counts; graph-legal ONLY if
     we still pad to fixed per-level maxima. Reported as the CEILING upper bound.
"""
import os, sys, glob, json, heapq
import numpy as np

TRACE_DIR = sys.argv[1]
D = 4
SPEECH = 15

def load_traces(d):
    T = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        if f.endswith("_layers.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        if "chain_ids" in z.files:
            T.append({k: z[k] for k in z.files})
    return T

def build_tree_map(tr, r):
    mask = tr["tree_root"] == r
    if not mask.any():
        return {}
    paths = tr["tree_path"][mask]; lens = tr["tree_len"][mask]
    ids = tr["tree_ids"][mask]; probs = tr["tree_probs"][mask]
    M = {}
    for j in range(len(paths)):
        L = int(lens[j]); pth = tuple(int(x) for x in paths[j][:L])
        M[pth] = (ids[j], probs[j])
    return M

def perlevel_kept(tmap, widths):
    """Return list of sets: kept[l] = set of token-paths (len l+1) retained at depth l."""
    root = tmap.get(())
    if root is None:
        return [set() for _ in widths]
    kept = []
    # level 0
    ids0, pr0 = root
    cand = [(float(np.log(max(p, 1e-12))), (int(t),)) for t, p in zip(ids0, pr0)]
    cand.sort(reverse=True)
    lvl = cand[:widths[0]]
    kept.append({p for _, p in lvl})
    frontier = lvl  # list of (cumlogprob, path)
    for l in range(1, len(widths)):
        cand = []
        for clp, path in frontier:
            child = tmap.get(path)
            if child is None:
                continue
            cids, cpr = child
            for t, p in zip(cids, cpr):
                cand.append((clp + float(np.log(max(p, 1e-12))), path + (int(t),)))
        cand.sort(reverse=True)
        lvl = cand[:widths[l]]
        kept.append({p for _, p in lvl})
        frontier = lvl
    return kept

def accept_len(tr, r, tmap, widths):
    kept = perlevel_kept(tmap, widths)
    cont = tr["cont"]; n = len(cont); L = 0
    for l in range(len(widths)):
        if r + 1 + l >= n:
            break
        tp = tuple(int(cont[r + 1 + k]) for k in range(l + 1))
        if tp in kept[l]:
            L += 1
        else:
            break
    return L

# ceiling-style total-Q best-first (upper bound), depth D
def bestfirst_Q(tmap, Q, D):
    root = tmap.get(())
    if root is None:
        return set()
    inc = set(); pq = []; tie = [0]
    def push(path, clp):
        heapq.heappush(pq, (-clp, tie[0], path)); tie[0] += 1
    ids0, pr0 = root
    for t, p in zip(ids0, pr0):
        push((int(t),), float(np.log(max(p, 1e-12))))
    while pq and len(inc) < Q:
        negc, _, path = heapq.heappop(pq)
        if path in inc or len(path) > D:
            continue
        inc.add(path)
        if len(path) < D:
            ch = tmap.get(path)
            if ch:
                cids, cpr = ch; base = -negc
                for t, p in zip(cids, cpr):
                    push(path + (int(t),), base + float(np.log(max(p, 1e-12))))
    return inc

def accept_Q(tr, r, inc, D):
    cont = tr["cont"]; n = len(cont); L = 0
    for l in range(D):
        if r + 1 + l >= n:
            break
        if tuple(int(cont[r + 1 + k]) for k in range(l + 1)) in inc:
            L += 1
        else:
            break
    return L

T = load_traces(TRACE_DIR)
tmaps = {}
for ti, tr in enumerate(T):
    for r in range(int(tr["n_roots"])):
        tmaps[(ti, r)] = build_tree_map(tr, r)

def passes(accfn, Nsp=SPEECH):
    out = []
    for ti, tr in enumerate(T):
        nr = int(tr["n_roots"]); pos = 0; p = 0; ok = True
        while pos < Nsp - 1:
            if pos >= nr:
                ok = False; break
            pos += accfn(ti, tr, pos) + 1; p += 1
        if ok:
            out.append(p)
    return np.array(out)

def summarize(name, accfn):
    accs = [accfn(ti, tr, r) for ti, tr in enumerate(T) for r in range(int(tr["n_roots"]))]
    p10 = passes(accfn, 10); p15 = passes(accfn, 15); p25 = passes(accfn, 25)
    return (name, float(np.mean(accs)),
            float(np.percentile(p15, 50)), float(np.percentile(p15, 95)),
            float(np.mean(p15)), float(np.mean(p10)), float(np.mean(p25)))

def chainK4_acc(ti, tr, r):
    cont = tr["cont"]; ci = tr["chain_ids"]; cv = tr["chain_valid"]; n = len(cont)
    A = 0
    for d in range(4):
        if r + 1 + d >= n or not cv[r, d]:
            break
        if int(ci[r, d, 0]) == int(cont[r + 1 + d]):
            A += 1
        else:
            break
    return A

rows = []
rows.append(summarize("chain_K4", chainK4_acc))

widthsets = {
    "pl[6,6,6,6]": [6, 6, 6, 6], "pl[7,6,6,5]": [7, 6, 6, 5],
    "pl[8,6,6,4]": [8, 6, 6, 4], "pl[7,7,5,5]": [7, 7, 5, 5],
    "pl[6,7,6,5]": [6, 7, 6, 5], "pl[5,6,7,6]": [5, 6, 7, 6],
    "pl[8,7,5,4]": [8, 7, 5, 4], "pl[10,6,5,3]": [10, 6, 5, 3],
    "pl[12,6,4,2]": [12, 6, 4, 2], "pl[8,8,5,3]": [8, 8, 5, 3],
    "pl[5,5,5,5](Q20)": [5, 5, 5, 5], "pl[7,7,7,7](Q28)": [7, 7, 7, 7],
}
for name, W in widthsets.items():
    rows.append(summarize(name + f" (Q={sum(W)})",
                          lambda ti, tr, r, W=W: accept_len(tr, r, tmaps[(ti, r)], W)))
# ceiling upper bounds
for Q in [16, 24]:
    rows.append(summarize(f"bestfirstQ{Q}_D4(ceil-UB)",
                          lambda ti, tr, r, Q=Q: accept_Q(tr, r, bestfirst_Q(tmaps[(ti, r)], Q, 4), 4)))

base = [r for r in rows if r[0] == "chain_K4"][0]
print(f"{'shape':24s} {'E[acc]':>7s} {'p50':>4s} {'p95':>4s} {'meanP':>6s} {'svd50':>6s} {'svdMean':>7s}")
for name, ea, p50, p95, mp, mp10, mp25 in rows:
    print(f"{name:24s} {ea:7.3f} {p50:4.1f} {p95:4.1f} {mp:6.2f} {base[2]-p50:6.1f} {base[4]-mp:7.3f}")
json.dump([{"shape": n, "E_acc": ea, "p50": p50, "p95": p95, "meanPasses15": mp,
            "meanPasses10": mp10, "meanPasses25": mp25} for n, ea, p50, p95, mp, mp10, mp25 in rows],
          open("sim_perlevel_results.json", "w"), indent=2)
