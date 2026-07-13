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

## M2 gate status
- Byte-identical greedy vs baseline: **NOT YET** (tree never armed on the prod V2 runner).
- Accept-len ≈ sim 3.24: **NOT YET** (needs the V2 rollout).
- Core correctness (mask, accept, shape, cap): **PROVEN on CPU** (79 tests + e2e smoke).
- Graph-cost gate (the program-level risk): **PASSED in M3-first spike** (21/29 ms @B1/B10).

## Ops
gpu0/1 claimed owner=treemtp for the M2 box runs, **released clean** (0 MiB, no containers).
No origin pushes; branch bundled to S3. Debug scaffolding (`VLLM_WONDERFUL_TREE_MTP_DEBUG`,
default off) kept in-tree to accelerate the V2 port. Harness + logs on S3
`results/tree-mtp/m2/`.
