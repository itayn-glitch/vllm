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
