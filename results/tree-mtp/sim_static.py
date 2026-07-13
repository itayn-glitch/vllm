"""M1: fixed-TOPOLOGY static-tree spec-dec simulator over spec-traces-v1.

Unlike ceiling sim.py (dynamic best-first Q-budget = per-step-variable topology),
this evaluates STATIC rank-trees whose parent<->child structure is FIXED every step
(only the token IDs filling each slot vary). A static tree is the graph-friendly shape:
its attention mask (qq_bias) is a compile-time constant, so one uniform-decode cuda
graph at q = 1+sum(nodes) serves every step.

A static tree = a set of rank-paths. Node (r0,r1,..,r_{l}) holds "the drafter's
rank-r_l child of the node reached by ranks (r0..r_{l-1})". The truth chain
cont[r+1..] is accepted to depth L iff (rank_0,...,rank_{L-1}) is in the tree, where
rank_k = rank of truth-token-k among its truth-prefix node's ranked children (inf if
the truth token is outside the captured top-16 or the node is missing).
"""
import os, sys, glob, json
import numpy as np

TRACE_DIR = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "sim_static_results.json"
D = 4
SPEECH = 15

def load_traces(d):
    T = []
    for f in sorted(glob.glob(os.path.join(d, "*.npz"))):
        if f.endswith("_layers.npz"):
            continue
        z = np.load(f, allow_pickle=True)
        if "chain_ids" not in z.files:
            continue
        T.append({k: z[k] for k in z.files} | {"_file": os.path.basename(f)})
    return T

def build_tree_map(tr, r):
    mask = tr["tree_root"] == r
    if not mask.any():
        return {}
    paths = tr["tree_path"][mask]; lens = tr["tree_len"][mask]
    ids = tr["tree_ids"][mask]
    M = {}
    for j in range(len(paths)):
        L = int(lens[j]); pth = tuple(int(x) for x in paths[j][:L])
        M[pth] = ids[j]
    return M

def truth_ranks(tr, r, tmap, D):
    """rank_l for l in [0,D): rank of cont[r+1+l] among children of truth-prefix node.
    inf if node missing or truth token outside captured top-16."""
    cont = tr["cont"]; n = len(cont); ranks = []
    for l in range(D):
        if r + 1 + l >= n:
            ranks.append(np.inf); continue
        prefix = tuple(int(cont[r + 1 + k]) for k in range(l))
        node = tmap.get(prefix)
        if node is None:
            ranks.append(np.inf); continue
        idx = np.where(node == int(cont[r + 1 + l]))[0]
        ranks.append(int(idx[0]) if len(idx) else np.inf)
    return ranks

# ---- static-tree builders (fixed topology; return set of rank-tuples + node count) ----
def caterpillar(widths):
    """main-line + alternatives: depth1 ranks 0..w0-1; deeper only rank-0 mainline
    node expands to its w_l alternatives. paths: (i,), (0,j), (0,0,k), (0,0,0,m)."""
    S = set(); w = widths
    for i in range(w[0]): S.add((i,))
    for j in range(w[1]): S.add((0, j))
    for k in range(w[2]): S.add((0, 0, k))
    for m in range(w[3]): S.add((0, 0, 0, m))
    return S

def bushy(layers):
    """layers=[C0,(P1,C1),(P2,C2),(P3,C3)]: depth1 root->C0; each depth kept the
    first P_l nodes (lexicographic by rank-tuple) expand to C_l children."""
    C0 = layers[0]
    S = set((i,) for i in range(C0))
    prev = sorted(S)
    for (P, C) in layers[1:]:
        parents = prev[:P]
        new = []
        for p in parents:
            for c in range(C):
                nn = p + (c,); S.add(nn); new.append(nn)
        prev = sorted(new)
    return S

def passes_p50(T, tmaps, static_set, Nsp=SPEECH):
    def acc(ti, tr, r):
        rk = truth_ranks(tr, r, tmaps[(ti, r)], D)
        L = 0
        for l in range(D):
            if tuple(rk[:l + 1]) in static_set:
                L += 1
            else:
                break
        return L
    out = []
    for ti, tr in enumerate(T):
        nr = int(tr["n_roots"]); pos = 0; passes = 0; ok = True
        while pos < Nsp - 1:
            if pos >= nr:
                ok = False; break
            pos += acc(ti, tr, pos) + 1; passes += 1
        if ok: out.append(passes)
    a = np.array(out)
    return a

def eacc(T, tmaps, static_set):
    accs = []
    for ti, tr in enumerate(T):
        for r in range(int(tr["n_roots"])):
            rk = truth_ranks(tr, r, tmaps[(ti, r)], D)
            L = 0
            for l in range(D):
                if tuple(rk[:l + 1]) in static_set: L += 1
                else: break
            accs.append(L)
    return float(np.mean(accs))

T = load_traces(TRACE_DIR)
tmaps = {}
for ti, tr in enumerate(T):
    for r in range(int(tr["n_roots"])):
        tmaps[(ti, r)] = build_tree_map(tr, r)

# chain-K4 baseline (rank-0 chain of depth 4) for reference
chainK4 = set((0,) * (l + 1) for l in range(4))

candidates = {
    "chain_K4(ref)": chainK4,
    "cat[12,6,4,2]": caterpillar([12, 6, 4, 2]),
    "cat[10,6,5,3]": caterpillar([10, 6, 5, 3]),
    "cat[8,7,5,4]": caterpillar([8, 7, 5, 4]),
    "cat[15,5,3,1]": caterpillar([15, 5, 3, 1]),
    "cat[16,4,3,1]": caterpillar([16, 4, 3, 1]),
    "bush[8,(3,2),(2,2),(1,2)]": bushy([8, (3, 2), (2, 2), (1, 2)]),
    "bush[6,(4,2),(2,2),(1,2)]": bushy([6, (4, 2), (2, 2), (1, 2)]),
    "bush[6,(3,3),(2,2),(1,1)]": bushy([6, (3, 3), (2, 2), (1, 1)]),
    "bush[10,(3,2),(2,1),(1,1)]": bushy([10, (3, 2), (2, 1), (1, 1)]),
    "bush[8,(4,2),(2,2),(2,1)]": bushy([8, (4, 2), (2, 2), (2, 1)]),
    "bush[6,(6,2),(3,1),(1,1)]": bushy([6, (6, 2), (3, 1), (1, 1)]),
    "bush[12,(4,2),(2,1),(1,1)]": bushy([12, (4, 2), (2, 1), (1, 1)]),
}

# baseline chain passes for saved computation
base_pa = passes_p50(T, tmaps, chainK4)
base_p50 = float(np.percentile(base_pa, 50))

rows = []
res = {}
for name, S in candidates.items():
    Q = len(S)
    if Q > 24 and name != "chain_K4(ref)":
        continue
    pa = passes_p50(T, tmaps, S)
    p50 = float(np.percentile(pa, 50)); p95 = float(np.percentile(pa, 95))
    ea = eacc(T, tmaps, S)
    saved = base_p50 - p50
    rows.append((name, Q, ea, p50, p95, saved))
    res[name] = {"Q_nodes": Q, "E_acc": ea, "passes_p50": p50,
                 "passes_p95": p95, "saved_vs_chainK4": saved}

rows.sort(key=lambda x: (-x[5], x[1]))
print(f"baseline chain-K4 passes_p50@{SPEECH} = {base_p50}")
print(f"{'shape':30s} {'Q':>3s} {'E[acc]':>7s} {'p50':>5s} {'p95':>5s} {'saved':>6s}")
for name, Q, ea, p50, p95, saved in rows:
    print(f"{name:30s} {Q:3d} {ea:7.3f} {p50:5.1f} {p95:5.1f} {saved:6.1f}")
json.dump({"baseline_chainK4_p50": base_p50, "candidates": res}, open(OUT, "w"), indent=2)
print("WROTE", OUT)
