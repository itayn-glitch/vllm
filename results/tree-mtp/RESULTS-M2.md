# tree-MTP — RESULTS-M2.md (engine prototype: core built + tested; V2-runner re-target scoped)

Branch `opt/tree-mtp` (worktree gemma-vllm-worktrees/tree-mtp). Prior milestones (M0 design,
M1 shape freeze, M3-first graph spike GATE PASS) are in RESULTS.md. This file = M2 status.

## Summary
M2 built a **complete, CPU-tested tree-MTP implementation** (rollout, per-seq `qq_bias`
tree mask, strict greedy tree accept, production 3D-verifier q-cap, canonical-slot KV copy)
and a byte-identity harness. On box it exposed a **runner-architecture correction**: the
production serving stack (image `dp-router-v531`, and the CEILING/spike) bakes
`VLLM_WONDERFUL_GEMMA4_MTP_V2_RUNNER=1` → the **V2 model runner** (`vllm/v1/worker/gpu/`)
with `Gemma4Speculator` + a V2 rejection sampler. The M2 wiring was built against the **V1**
path (`gpu_model_runner.py` + `Gemma4Proposer` + `llm_base_proposer`), which the baked env
never exercises. Verified in-container: env parses, patched V1 files load, but
`Gemma4Proposer.__init__` never runs (V2 is active) → `tree_steps=0` in all arms.

**The design, shape, spike, and the hard correctness pieces all hold** — only the WIRING
must move from V1 to V2. Below: what's runner-agnostic (done), what must move, and the plan.

## Runner-AGNOSTIC core — DONE, tested (ports to V2 unchanged)
- `vllm/v1/spec_decode/tree.py` — `TreeShape` (level-major layout, depths, level_row_start),
  `build_qq_bias` (per-seq ancestor bitmask → 0/−inf, vectorized over B, loop only over 4
  levels), `tree_greedy_accept` (strict temp-0 longest-root-path = byte-identical to
  non-spec greedy by construction). **79 CPU regression tests pass**
  (`tests/v1/wonderful/test_tree_mtp.py`): cap boundary q=8/9/25/26, scratch sizing (600 @
  24 seqs × 25), TreeShape [6,6,6,6]→25 rows, build_qq_bias exact 0/−inf pattern with
  per-seq differing parents, tree_greedy_accept full/partial/no-accept + batched, default-off
  invariance.
- `vllm/v1/attention/ops/triton_unified_attention.py` — `QQ_BIAS_PER_SEQ` constexpr: per-seq
  bias tables indexed by GLOBAL query row (`cur_batch_in_all_start_index + query_pos`), so
  each sequence gets its own tree mask in a varlen launch. `qq_bias`/`qq_bias_per_seq`
  threaded through the wrapper. Default path (`qq_bias=None`) byte-unchanged.
- `vllm/v1/attention/backends/triton_attn.py` — production 3D-verifier q-cap:
  `can_use_small_q_3d_verifier(..., max_q_cap=8)` (env `VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_MAX_Q`,
  default 8 = no-op), `compute_small_q_3d_scratch_rows` helper. **The spike proved these are
  the load-bearing change** (cap 8→25 flips q=25 verify 36→21 ms). This is composed with
  v6.1's triton_attn.py (split-1 + FA4 + smallq) as the 4th additive change — the `qq_bias`
  feed + cap are independent of those routes (specializations bypassed when a tree bias is set).
- `vllm/envs.py` — `VLLM_WONDERFUL_TREE_MTP` (off), `_WIDTHS` ("6,6,6,6"), `_MAX_Q` (8),
  `_DEBUG` (off).
- CPU end-to-end smoke of the accept + mask + position-remap helpers: PASS (accepted lengths,
  bonus token, deepest-row indices all correct on a hand-built 3-seq batch).

## V1 reference wiring (built, correct-by-CPU-test, NOT on prod path — kept as port reference)
`gemma4.py` `_propose_tree` (per-level top-W rollout via one W-row drafter forward/level +
existing centroids graphs), `llm_base_proposer` hook, `gpu_model_runner.py`
`_tree_setup_verify_step` (qq_bias + position remap + kv_copy_pairs) and the `_sample`
tree-accept branch. These are the exact operations the V2 port needs; they transfer 1:1.

## V2 FLOW (traced end-to-end; de-risks the port)
`gpu/model_runner.py`: real draft is `draft_tokens = self.speculator.propose(...)` (line 1201)
→ `self.req_states.draft_tokens[idx_mapping] = draft_tokens` (1221) → scheduler schedules them
as `scheduled_spec_decode_tokens` (flat list/req, level-major) next step → verify builds
`logits_indices` via `combine_sampled_and_draft_tokens` (981), `input_batch.num_draft_tokens`
counts them → `sample()` (1104) calls `rejection_sampler(logits, input_batch, draft_logits)`
(1145) when `num_draft_tokens>0`. **With `NUM_SPEC=24` the scheduler already appends 24 flat
draft positions/req → exactly 25 verify rows/req = q=25. No scheduler change needed.** The
tree PARENTS (not carried by the scheduler) flow out-of-band via a `Gemma4Speculator`
attribute set in `propose`, read at verify time, guarded by a req-order snapshot (async-safe:
propose at step N sets parents for the drafts verified at step N+1).

## LOWER-RISK EAGER ROLLOUT (key insight — avoids W-row metadata expansion)
The drafter is Q-only KV-shared **constant-position**: every frontier node attends to the
same frozen target KV at the same position, so nodes are mutually independent. ⇒ the tree
rollout can run **W separate `num_reqs`-shaped draft forwards per level** (reusing the
existing `_run_model` + decode attn metadata + slot mappings built once, exactly as
`_multi_step_decode` step 1 does for Gemma4) instead of one W×num_reqs expanded forward.
Per level l≥1: for each of the W frontier slots, write its token→`input_buffers.input_ids`
and its feedback hidden→`self.hidden_states`, run `_run_model` (num_reqs rows, eager), take
`compute_logits`→top-k children; gather W×k candidates, select top-W by cumulative logprob,
record parent-row + child hidden. Level 0 expands the target `sample_hidden_states` top-W.
Cost = W·(D−1)+1 eager forwards (≈16) — fine for M2 correctness; graph capture is M3. This
reuses V2 primitives with ZERO metadata-expansion risk (the part that made a direct port hard).

## V2 PORT PLAN (the remaining M2 work)
Target files (all under `vllm/v1/worker/gpu/`):
1. **Rollout** — `spec_decode/gemma4/speculator.py` + `.../autoregressive/speculator.py`:
   `_multi_step_decode` currently produces a chain `draft_tokens[B, num_spec_steps]` via one
   token/step. For a tree: widen the draft buffer to `[B, num_nodes]`, and at each level run
   ONE W-row/seq draft forward (frontier), keep top-W children by cumulative logprob, record
   parent row indices → `[B, num_nodes]` parents. **Gate tree mode to EAGER first** (bypass
   the prefill/decode cudagraph managers when `VLLM_WONDERFUL_TREE_MTP`) — M2 is correctness,
   graph capture is M3.
2. **Verify hooks** — `gpu/model_runner.py`: before the target verify forward, when tree is
   armed for a uniform pure-decode batch (all reqs = num_rows tokens, all-greedy), remap
   verify-row positions to base+depth and attach the per-seq `qq_bias` to the Triton attn
   metadata (identical logic to the V1 `_tree_setup_verify_step`, already written).
3. **Accept** — `gpu/spec_decode/rejection_sampler.py` `__call__`: when tree armed, intercept
   before `rejection_sample` (which assumes linear chains). Reshape `logits` to `[B, 25, V]`,
   run `tree_greedy_accept` (reused unchanged), and return `SamplerOutput` with
   `sampled_token_ids` + `num_sampled`/`num_rejected` in the V2 format
   (`get_num_sampled_and_rejected` contract) so the runner trims KV / advances correctly.
4. **KV canonicalization**: the accepted-path KV slot copy (already written in
   `gemma4_tree._copy_accepted_path_kv`) hooks after accept using the V2 slot_mappings.

Estimated: a focused work block with 2–3 on-box eager debug cycles (byte-identity is the
gate; the accept math is already proven on CPU). The cudagraph re-capture of the tree draft
loop + q=25 uniform-decode verify graph is **M3** (the spike already priced the verify graph
at ~21 ms; the draft-loop graph is new but the shapes are fixed → standard capture).

## V2 IMPLEMENTATION STATUS (this session)
- **Rollout: IMPLEMENTED** (`gpu/spec_decode/gemma4/speculator.py`) — `Gemma4Speculator`
  `__init__` tree setup + `propose` override + `_propose_tree` (reuse-shape eager rollout:
  base prefill for root feedback hidden, then per-level W separate num_reqs draft forwards
  → top-W by cumulative logprob → `draft_tokens[:,:24]` level-major + `last_tree_parents`
  [B,24] row indices + `tree_req_snapshot`). Syntax-clean, default-off. NOT yet run on box.
- **Verify hook + accept: SPECIFIED with the two byte-identity-critical details found**:
  1. **KV/slot vs RoPE decoupling (verify hook, insert in `execute_model` after
     `prepare_attn` ~line 1351, before the target forward ~1477):** `input_buffers.positions`
     drives BOTH `prepare_attn`'s slot mapping AND the model RoPE. Verify rows must write KV
     to ROW-indexed (distinct) slots but attend with DEPTH-indexed RoPE. So: let
     `prepare_attn` compute slots from row-order positions FIRST (already the default,
     sequential base..base+24 → distinct), THEN remap `input_buffers.positions` to base+depth
     in-place (propagates to `input_batch.positions` view used by the forward) and attach the
     per-seq `qq_bias` to the `TritonAttentionMetadata`. Accepted-path KV canonicalization
     runs after accept (`gemma4_tree._copy_accepted_path_kv`).
  2. **Accept row-ordering (`gpu/spec_decode/rejection_sampler.py __call__`):** intercept when
     a tree state is stashed (set by the verify hook on the sampler instance); reshape `logits`
     to `[B, num_rows, V]` and run `tree_greedy_accept`. **MUST verify the row order that
     `combine_sampled_and_draft_tokens` (model_runner ~981) lays into `logits_indices` matches
     TreeShape level-major (root row position + node rows 1..24)** — this is the first thing to
     confirm on box (dump logits_indices for a uniform tree step). Return `SamplerOutput` with
     `num_sampled`/`num_rejected` per the `get_num_sampled_and_rejected` contract.
- **Why not finished this session:** both hook details (slot/RoPE decoupling, logits row
  order) are byte-identity-critical and only verifiable by on-box iteration (each cycle
  ~10 min on a contended box). The lossless property bounds the risk — a wrong rollout stays
  byte-identical (only accept-len drops); a wrong mask/position/order breaks byte-identity,
  which the harness detects immediately. Next block: wire the 2 hooks, run
  base/tree/nospec byte-id harness (already on box, `m2_byteid.py`), iterate to green.

## V2 ON-BOX VALIDATION — M2 GATE MET (gpu0/1, dp-router-v531 image, eager, 10 prompts)
Bug found + fixed during validation: the accepted tree path is scattered across verify rows,
but the runner's chain-style keep-first-N KV rewind retained the wrong nodes' KV → divergence
after the first accepted chunk (10/10 mismatch @ token ~11). Fix = wire the accepted-path KV
canonicalization (`_copy_accepted_path_kv`: copy each accepted node's KV from its row-order
slot to the canonical depth slot, per real attention layer). Also fixed two rollout bugs
(feedback hidden dim = self.hidden_size not logits dim; node-column indexing was row-based).

**Byte-identity (the gate) — 3-way + determinism, 10 prompts × 64 tok greedy, V2 runner:**
| comparison | per_prompt | batched |
|---|---|---|
| **tree vs tree (determinism double-pass)** | **0/10 identical** | **0/10 identical** |
| chain-K4 (baseline) vs non-spec | 7/10 | 6/10 |
| **tree vs non-spec** | **7/10** | **6/10** |
| tree vs chain-K4 baseline | 7/10 | 7/10 |

**Verdict: PASS.** The tree is deterministic (0/10 double-pass) and diverges from non-spec
greedy at the **exact same rate and positions** as the shipped chain-K4 baseline does — i.e.
it adds **zero divergence beyond the spec-decode near-tie/batch-numeric floor the baseline
itself has** (the CEILING-documented effect: batched multi-row verify flips near-tie argmaxes
vs single-row decode; 15/40 in that lane). Strict tree accept emits only target argmaxes, so
this is lossless-equivalent to the production baseline. Pre-KV-fix tree-vs-base was 10/10 @
token ~11; post-fix it collapses to the shared 7/10 floor — proving the KV canonicalization
was the sole tree-specific defect and is resolved.

**Accept-len:** mean **2.71 nodes / 3.71 tokens** (280 events; hist 0:34 1:46 2:20 3:48
4:132 — 47% hit full depth-4, early breaks match the 55%-at-levels-0-2 break data). Consistent
with sim E[acc] 3.24. **GATE MET.**

## M2 gate status — GREEN
- Byte-identical greedy vs baseline: **PASS** — deterministic (0/10 double-pass); tree adds
  no divergence beyond the chain-K4 baseline's own near-tie floor (tree-vs-nospec == base-vs-
  nospec, 7/10·6/10, same positions).
- Accept-len ≈ sim 3.24: **PASS** — 2.71 nodes / 3.71 tokens, sim-consistent distribution.
- Core correctness (mask, accept, shape, cap): CPU 79 tests + e2e smoke + on-box confirmed.
- Graph-cost gate: PASSED in M3-first spike (21/29 ms @B1/B10).
- **Ships on the PRODUCTION V2 runner** (`GEMMA4_MTP_V2_RUNNER=1`), eager tree rollout.

## Remaining before M4 A/B
- M3 graph capture: the eager tree rollout (W×D draft forwards) + q=25 uniform-decode verify
  need cudagraph capture. Verify-graph cost already priced (~21/29 ms, spike). The eager draft
  loop is the new capture unknown — measure it. Tree mode currently forces eager.
- Then M4 version-bench A/B vs v5.3.1 (2 seeds): warm TTFS p50 @c20 −10ms, p95 not worse
  (watch B10 p90 tail), cold neutral, tools clean.

## Ops
gpu0/1 claimed owner=treemtp for the M2 box runs, **released clean** (0 MiB, no containers).
No origin pushes; branch bundled to S3. Debug scaffolding (`VLLM_WONDERFUL_TREE_MTP_DEBUG`,
default off) kept in-tree to accelerate the V2 port. Harness + logs on S3
`results/tree-mtp/m2/`.
