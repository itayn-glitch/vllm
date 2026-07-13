# tree-MTP — RESULTS-M3.md (graph capture: draft cost measured, verify-graph blocker characterized)

Branch `opt/tree-mtp`. Prior: M0 design, M1 shape freeze, M2 GATE MET (byte-identical eager
tree on the prod V2 runner, accept-len ~sim). This file = M3 (cudagraph) findings.

## Draft-loop cost (the coordinator's "new capture unknown") — MEASURED, cheap
Eager tree vs eager chain-K4, per-decode-step wall (both enforce_eager, so the shared eager
verify ~70ms cancels → delta = tree's extra draft cost W·(D-1)+1≈18 forwards vs chain's ~4,
plus tree accept):
| B | chain-K4 step_p50 | tree step_p50 | tree EXTRA |
|---|---|---|---|
| 1 | 71.7 ms | 73.4 ms | **+1.8 ms** |
| 10 | 71.7 ms | 75.1 ms | **+3.4 ms** |
**⇒ the reuse-shape draft loop (W separate num_reqs draft forwards/level) is cheap eager;
graphing the DRAFT loop is UNNECESSARY.** Each extra draft forward is a tiny KV-shared
single-token decode (~0.1ms). This de-risks the whole rollout-capture concern.

## Verify graph — the prize driver, already priced
Spike (RESULTS.md) proved the q=25 uniform-decode verify graphs to **21/29 ms @B1/B10** with
the 3D-verifier cap raised to 25 + 600-row scratch (vs 70 ms eager, 36/39 ms 2D-fallback).
That is the −17 ms lever. The tree must run its verify through THAT graph.

## Tree-verify-under-cudagraph — BLOCKER precisely characterized (remaining M3 work)
Enabling cudagraphs (no enforce_eager) for the tree makes the graphed output diverge from the
known-correct EAGER tree **9/10 (per-prompt) / 10/10 (batched), first divergence ~token 5** —
worse than the 7/10 near-tie floor, and diverging early. Root cause (diagnosed on box):

- The target **decode FULL graphs are captured by `capture_model()` →
  `self.cudagraph_manager.capture(self.model, self.model_state, self.input_buffers, ...)`**
  (model_runner.py:711), a DEDICATED routine that builds its own attention metadata and calls
  the model directly — it does **NOT** go through `execute_model`. So my verify hook (and the
  `_tree_capture_stub` I added to `execute_model`'s dummy branch) never runs during decode-graph
  capture. Instrumented proof: `_tree_capture_stub` fired exactly **once, at the PREFILL bucket
  (768 tok/req)** — never at a decode/verify bucket.
- Result: the captured decode graph records the attention kernel with **`qq_bias=None`** (the
  capture path never sets it). At replay, setting `md.qq_bias` on the real step is ignored
  (the graph already baked the None-path kernel launch) → the tree mask is not applied →
  deep-node argmaxes are computed under full causal instead of ancestor-only → wrong tokens
  accepted → early divergence. (The determinism 0/10 and eager byte-identity from M2 are
  unaffected — this is purely a graph-capture-path gap.)

### Fix (well-defined, the next M3 step)
Inject the persistent `qq_bias` buffer + tree position layout into the **cudagraph manager's
capture path** so the captured decode kernel records the qq_bias route (contents irrelevant at
capture; real steps rewrite the buffer — the persistent-buffer plumbing from this milestone is
already in place). Concretely: extend `CudaGraphManager.capture` (vllm/v1/worker/gpu/
cudagraph_utils.py) to attach `runner._tree_qq_bias_buf` to the TritonAttentionMetadata it
builds for the tree decode bucket (q = num_rows = 25), analogous to `_tree_capture_stub` but at
the real capture site. Also confirm the position remap (base+depth) is applied for the captured
bucket's position buffer (it's a persistent input buffer, so rewriting per real step should
suffice, but verify under the manager's capture). Then re-run the graphed byte-id check
(expect graphed == eager tree == 7/10 near-tie floor) before M4.

Alternative if manager-capture injection is hard: force the tree verify to run PIECEWISE (the
attention op stays a real kernel launch that reads live qq_bias) — measure whether PIECEWISE
verify still hits ~25 ms or regresses toward eager.

## UPDATE — capture fix LANDED + graphed byte-id PASS, but graphed TIMING shows the prize erodes

**Fix implemented:** `capture_attn_hook` param added to `ModelCudaGraphManager.capture`
(cudagraph_utils.py); the runner (`_tree_capture_attn_hook`, capture_model) attaches the
persistent `qq_bias` buffer at the q=num_rows decode capture bucket → the captured verify
kernel records the qq_bias route; real steps rewrite the buffer (read at replay). Verified:
caphook fired 32× at decode buckets (400=16×25, 375=15×25, …).

**Graphed byte-identity GATE — PASS.** Under cudagraphs (10 prompts × 64 tok):
| comparison | per_prompt | batched |
|---|---|---|
| graphed-tree determinism (double-pass) | **0/10** | **0/10** |
| graphed-tree vs nospec | 6/10 | 8/10 |
| graphed-**chain** vs nospec (graphed baseline floor) | 8/10 | 8/10 |
| graphed-tree vs graphed-chain | 6/10 | 7/10 |
Graphed tree adds **zero divergence beyond the graphed-chain baseline floor** and is
deterministic. Before the fix it was 9-10/10 @ tok~5 (mask ignored). Correctness under graph
is proven.

**Graphed step-time (CUDA-event, ctx 9.6k) — the prize erodes:**
| B | chain step_p50 | tree step_p50 | tree − chain | net TTFS (3·tree − 4·chain) |
|---|---|---|---|---|
| 1 | 17.68 ms | 22.35 ms | +4.67 | **−3.7 ms** |
| 10 | 20.77 ms | 50.25 ms | +29.5 | **+67 ms (LOSS)** |

TWO erosion sources vs the CEILING −17/−20 projection:
1. **Graphed q=25 3D verify is +3.3 ms/step over q=5** (tree 21.0 vs chain 17.7 @B1;
   reproduced in the spike, arm C 21.0 vs arm A 17.4). CEILING's "verify flat in q" held for
   the **eager** curve (69–72 ms flat), but the **graphed** 3D split-KV verifier is measurably
   slower at q=25 than q=5 (more scratch rows / softmax segments). This +3.3 ms/step alone
   caps the B=1 net at ~−3.7 ms — **below the −10 ms gate**.
2. **The eager reuse-shape draft loop (W·(D-1)≈18 sequential num_reqs forwards) is cheap
   eager-vs-eager (M2: +1.8/3.4 ms, verify dominated both) but EXPENSIVE under graphs at B>1**
   (chain draft is graphed/near-free; tree draft stays eager → +29 ms @B10). Fixable with a
   **batched draft loop** (D-1 forwards of W·num_reqs rows — the metadata-expansion deferred in
   M2), which would cut B=10 draft cost ~6×. B=1 would still net ~−3.7 ms (verify-bound).

**Provisional M4 verdict (step-time proxy): the tree does NOT clear the −10 ms @c20 gate as
implemented** — net ~−3.7 ms @B1 and a LOSS @B10. Even with the batched-draft fix (recovers
B10 draft), the graphed-q25-verify +3.3 ms/step erosion caps the win well under the CEILING
projection. This refines CEILING: the "flat-in-q verify" premise is eager-only; graphed q=25
carries a real per-step tax that eats the 1-pass savings.

**Recommendation:** before a full c20 A/B verdict, either (a) implement the batched draft loop
for the tree's best shot (recovers B10, but B1 stays ~−3.7 ms), or (b) accept the step-time
proxy verdict (below gate) as a valuable negative. The correctness result (byte-identical
graphed tree, deterministic) stands regardless.

## M3 status
- Draft-loop capture: **not needed** (eager cheap, +1.8/3.4 ms) — measured.
- Verify graph cost: **priced** (21/29 ms, spike).
- Tree-verify-under-graph: **BLOCKED** on injecting qq_bias at the cudagraph-manager capture
  site (decode graphs bypass execute_model). Fix scoped above. Until then, tree runs correct
  but EAGER-verify (byte-identical, M2-green) — not yet fast.
- **M4 A/B is gated on this fix** (an eager-verify tree loses: ~73 ms/step vs chain's graphed
  ~20 ms). Do NOT run M4 until the tree verify is graphed.

## Ops
gpu0/1 owner=treemtp, released clean. No pushes; bundled to S3. Debug env
`VLLM_WONDERFUL_TREE_MTP_DEBUG` (default off) kept for the capture-path work. Harness + logs:
S3 `results/tree-mtp/m3/`.
