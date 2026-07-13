# tree-MTP — RESULTS.md (M0 + M1 + M3-first graph spike)

Deliverables: `DESIGN.md` (M0), this file (M0 audit + M1 sim-validated shape freeze),
`sim_static.py` / `sim_perlevel.py` (M1 code), `sim_perlevel_results.json`,
`sim_static_results.json`. Fixture reused: `validation/spec-traces-v1/` (40 convs).

## M0 — design audit (see DESIGN.md for the full spec)
Key code findings that shape the design:
- **Tree-mask hook already present:** `qq_bias` (query×query additive bias, applied only to
  the self-attention block among appended verify rows; prefix keys always attended) is fully
  wired through `triton_unified_attention.py` (kernel `USE_QQ_BIAS`, `load_qq_bias_tile`)
  but fed `None` at all 3 `triton_attn.py` call sites. **No attention-kernel rewrite needed.**
- **No EAGLE/Medusa tree infra in our vintage** (0 hits for tree_attn/spec_token_tree/…) —
  everything host-side (tree metadata, mask builder, rollout, tree accept) is net-new but
  additive; the kernels are untouched.
- **3D split-KV small-q verifier is hard-capped `max_seqlen_q ≤ 8`** and sized for
  `max_num_seqs×(K+1)=120` scratch rows. A q=25 tree needs the cap raised to ≥25 AND scratch
  grown to `max_num_seqs×25=600` rows, else it falls to the ~70 ms 2D path. **This is the
  gating blocker** (DESIGN §b/§7) — the ceiling's "graphed→18–25 ms" is the q≤8 verifier.
- Rollout is exact (`gemma4.py` constant_draft_positions, KV-shared Q-only MTP), confirming
  CEILING's byte-identity claim; greedy tree accept is byte-identical by construction.

## M1 — sim-validated shape freeze

Two simulators over the real fixture (drafter's captured top-16 children per node + forced
truth path). Both are the CEILING sim's accept logic, restricted to graph-legal tree shapes.

**Reproduction check (validates the simulator):** ceiling-style total-Q best-first at D4
reproduces CEILING exactly — Q24 → **E[acc] 3.301, passes_p50@15 = 3 (saves 1)**; Q16 →
3.177, p50 4 (saves 0). Matches CEILING.md's table (D4Q24 −17/−20; D4Q16 0 saved).

**Family sweep (Q ≤ 24, D=4; baseline chain-K4 = E[acc] 2.358, passes_p50 4.0, mean 4.64):**

| shape (per-level widths) | Q | E[acc] | passes p50 | p95 | mean passes | mean saved |
|---|---|---|---|---|---|---|
| **[6,6,6,6] (FROZEN)** | 24 | 3.238 | **3.0** | 5.1 | 3.67 | **0.97** |
| [6,7,6,5] | 24 | 3.245 | 3.0 | 6.0 | 3.67 | 0.97 |
| [7,6,6,5] | 24 | 3.233 | 3.0 | 6.0 | 3.67 | 0.97 |
| [8,6,6,4] | 24 | 3.209 | 3.0 | 6.0 | 3.67 | 0.97 |
| [7,7,5,5] | 24 | 3.241 | 4.0 | 5.0 | 3.64 | 1.00 |
| [8,7,5,4] | 24 | 3.214 | 4.0 | 5.1 | 3.67 | 0.97 |
| [10,6,5,3] | 24 | 3.167 | 4.0 | 6.0 | 3.67 | 0.87 |
| [12,6,4,2] (wide-early) | 24 | 3.090 | 4.0 | 6.0 | 3.74 | 0.90 |
| [5,5,5,5] | 20 | 3.193 | 4.0 | 5.1 | 3.72 | 0.92 |
| [7,7,7,7] | 28 | 3.284 | 3.0 | 5.0 | 3.56 | 1.08 |
| — best-first Q24 (ceiling UB) | 24 | 3.301 | 3.0 | 5.1 | 3.62 | 1.03 |
| — fixed-TOPOLOGY rank-trees (sim_static) | ≤24 | 2.74–2.87 | 4.0 | 6.0 | — | 0.0 |

### Findings
1. **A graph-legal fixed-per-level tree captures ~95% of the ceiling** (mean-passes-saved
   0.97 vs 1.03; E[acc] 3.24 vs 3.30). The −17/−20 ms prize is NOT lost to the graph
   constraint — provided the graph itself is cheap (DESIGN §7).
2. **FROZEN = `[6,6,6,6]`** (24 nodes, q=25). Chosen for: saves 1 pass p50 (meets the
   ceiling criterion), highest-tier E[acc] among graph-legal Q≤24, best/tied p95, and the
   simplest mask/topology (uniform width). `[6,7,6,5]` is an equivalent alternate.
3. **CEILING's "wide-early taper" directive is REFUTED for pass-savings.** Tapered shapes
   ([12,6,4,2], [10,6,5,3]) give the *worst* pass-savings (0.87–0.90) and lower E[acc]. The
   first-speech pass is saved by occasionally reaching depth 4, which needs width kept at the
   deep levels — a balanced tree, not a bushy-shallow one. (Wide-early still helps E[acc]
   marginally, but median passes is the TTFS-relevant metric.) Front-loading beyond balance
   ([8,8,5,3], [7,7,5,5]) pushes E[acc] up but drops p50 back to 4.
4. **Fixed-TOPOLOGY rank-trees (mask constant every step) save 0 passes** (E[acc] ≤2.87) —
   too rigid. The per-step-variable mask (runtime `qq_bias` buffer) is REQUIRED to reach the
   win, and it is graph-legal (DESIGN §b). This justifies feeding `qq_bias` as data rather
   than baking a static mask.
5. Q=28 [7,7,7,7] would add ~0.1 pass but needs q=29 rows / 696-row scratch — not worth the
   larger graph vs the Q≤24 budget; stay at 24.

## M3-first GRAPH SPIKE — RUN (coordinator-approved; gpu0/1 claimed owner=treemtp,
released clean; S3 `results/tree-mtp/spike/{spike_q25_graph.py,out_A/B/C.json,spike.log}`)

Method: real spec engine (gemma4_mtp, dp-router-v531 image, single engine, cuda graphs ON,
ctx 9.6k, 160 greedy steps). K=24 chain ⇒ every decode step is a q=25 uniform-decode
verify = the exact graph/kernel shape a 24-node D4 tree uses (verify cost depends on q,
not mask contents). Spike-scoped in-process monkeypatch raises the 3D-verifier q-cap;
scratch via ROWS env (+ the auto-invariant `max_num_seqs×(K+1)`).

**Graphed step_p50 (ms) — CUDA-event timed `runner.execute_model`:**

| arm | q | verify path | B=1 | B=10 | B=1 p90 | B=10 p90 |
|---|---|---|---|---|---|---|
| A: chain-K4 stock (control) | 5 | 3D split-KV | **17.39** | **20.42** | 17.4 | 23.6 |
| B: K24, stock q-cap (fallback) | 25 | 2D unified | 36.23 | 38.57 | 36.6 | 69.2 |
| C: K24, cap=25 + ROWS=600 | 25 | 3D split-KV | **21.04** | **29.02** | 21.3 | 53.6 |

Findings:
1. **GATE PASS.** Arm C's step (which still carries **24** draft levels vs a real D4 tree's
   4) is 21.0/29.0 ms — the q=25 verify component is ≈14–20 ms, well ≤ the ~25 ms gate.
   Control arm A reproduces the CEILING/adaptive-K graphed anchor (17.4/20.4 ≈ 18/20 ms).
2. **The 3D cap raise is REQUIRED and works at q=25:** identical config except cap 8→25
   cuts the step 36.2→21.0 (B1, −15.2) / 38.6→29.0 (B10, −9.6). The 2D fallback would eat
   the prize (tree step 36–39 ms ⇒ net +20…+40 ms vs chain).
3. **q25-vs-q5 3D-verifier delta (coordinator ask):** arm C − arm A = +3.65 ms @B1 /
   +8.6 ms @B10 — and that delta INCLUDES 20 extra draft levels, so the pure width cost of
   the 3D verifier at q=25 is small at B1 (≈1–3 ms) and moderate at B10 (bounded ≤8.6).
4. **Capture cost ≈ FREE:** init wall ~230 s in ALL arms (q=25/600-row capture adds ~0);
   memory 73.1 vs 69.4 GiB (+3.7 GiB for the K24 config incl. 600-row scratch).
5. **Net-TTFS projection** (ceiling model, chain 4 passes → tree 3 at first speech), using
   the conservative bound tree_step ≤ arm-C step: B=1: 3×21.04 − 4×17.39 = **−6.5 ms**
   worst-case; correcting for the 20 extra draft levels (A→C total delta 3.65 ms ⇒ per-level
   ≲0.2 ms graphed) the realistic tree step ≈ 18 ms ⇒ **≈ −17 ms — on the CEILING prediction**.
   B=10: worst-case bound +5.4 ms, draft-corrected ≈ **−10…−13 ms** (vs CEILING −20; the B10
   width cost is real). p90 tails at B10 (53.6 vs 23.6) need attention in M2/M4.
6. Caveats: route counters read 0 (introspection path wrong — path attribution rests on the
   cap-flip delta, which is unambiguous); spike did NOT byte-check outputs (M2's job);
   B10 was closed-loop 10-seq batches, near-uniform decode.

## Milestone status
- **M0 DESIGN.md — DONE** (feasible build; kernel hook exists; blocker priced).
- **M1 shape freeze — DONE**: `W=[6,6,6,6]`, D4, q=25, E[acc] 3.24, saves 1 pass p50,
  ~0.97 mean passes saved (≈95% of ceiling).
- **M3-first graph spike — DONE, GATE PASS**: graphed q=25 verify lands ≈14–20 ms with the
  3D cap raised (required); capture free; projected net TTFS ≈ −17 ms @B1 / −10…−13 @B10.
- **M2 (engine prototype: tree rollout + qq_bias mask + strict accept, byte-identity) and
  M4 (version-bench A/B vs chain-K4 v5.3.1) — UNBLOCKED, next.** M2 must also production-ize
  the cap/scratch changes with regression tests (spike used a dev monkeypatch).
