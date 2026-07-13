# tree-MTP — DESIGN.md (M0)

Lane: **tree-MTP** (owner=treemtp). Shallow-wide tree speculative decoding with STRICT
lossless acceptance for Gemma-4 MTP, derived from the spec-ceiling analysis
(`results/spec-ceiling/{CEILING.md,RESULTS.md}`).

**One-line verdict of this design:** the engine plumbing for a tree verify already
exists in our fork (the `qq_bias` query×query mask hook is fully wired, just fed `None`),
the drafter rollout is exact (Q-only KV-shared fixed-position MTP), and a graph-legal
fixed-per-level tree shape reproduces ~95% of the ceiling's pass-savings. **The entire
prize (−17/−20 ms) is still gated on ONE unresolved, now-priced cost: getting a q≈25
uniform-decode verify to run at ~18–25 ms under a cuda graph.** The fast 18 ms anchor in
CEILING is the 3D split-KV small-q verifier, which is **hard-capped at `max_seqlen_q ≤ 8`**
and sized for `max_num_seqs×(K+1)=120` scratch rows; a q=25 tree needs the cap raised to
≥25 **and** scratch grown to `max_num_seqs×25 = 600` rows (@24 seqs), or else it falls to
the 2D unified path whose graphed cost is unknown and plausibly ≫18 ms. **Recommendation:
run a cheap M3-first graph spike to price that number BEFORE the M2 engine build** (see §7).

---

## 0. What the ceiling established (inputs, treated as given)
- Best geometry **D4·Q24** (depth 4, ~24 nodes): saves 1 verify pass p50 at first-speech
  → net **−17/−20 ms @c1/@c10 IF the tree-width verify is cudagraph-captured**; on current
  serve (eager, no graph at q>5) it is **+139/+134 ms = hard fail**.
- Verify target-forward is **FLAT 69–72 ms across q=5..25** eager, both B=1,10 (width is
  compute-free; the cost is weight/KV-BW). Graphed chain q=5 ≈ **18/20 ms**. So the tree
  penalty is a **cuda-graph-absence tax (~50 ms/pass), not compute**.
- Depth is serial draft time (~0.81 ms/level); **D4 = same depth as today's chain-K4**, so
  a D4 tree adds **no draft-latency** vs baseline — width only changes which tokens draft.
- Drafter is calibrated (oracle D8 6.94 vs chain 2.36); realistic Q24 reaches E[acc] 3.30.
- Fuzzy acceptance is DEAD (13% flips). **STRICT lossless only.** Greedy temp-0 output must
  stay byte-identical to non-speculative.
- Break data: 55% of chain breaks at levels 0–2, 30% after punctuation, Hebrew 24%.

---

## (a) Tree attention mask in the verify pass

### The hook already exists — `qq_bias`
Our `triton_unified_attention.py` core kernel takes an optional **`qq_bias`** tensor of
shape `(q_len, q_len)` that is added to the attention scores **only for the KV keys that
correspond to query rows** (the appended verify/tree rows). Mechanism (verified in code):
- `load_qq_bias_tile` (`triton_attention_helpers.py:379`): `key_rel_pos = seq_offset −
  context_len`; the bias is loaded as `qq_bias[query_pos, key_rel_pos]` and masked to
  `is_query_key = 0 ≤ key_rel_pos < q_len`. **Prefix (context) keys get bias 0 → every
  verify row always attends fully to the KV prefix.** The bias only constrains the
  self-attention block among the appended rows.
- Applied at `triton_unified_attention.py:562` as `S += load_qq_bias_tile(...)` inside the
  KV loop, on top of the existing causal `seq_mask`.
- **Today all three call sites in `triton_attn.py` pass `qq_bias=None`** (lines 768/817/856)
  — the plumbing (`USE_QQ_BIAS`, `qq_bias_ptr`, `qq_bias_stride_0`, tile loader) is fully
  present and dead only for lack of a producer. This is the single biggest de-risking: **no
  attention-kernel rewrite is needed.**

### Tree mask construction (what we feed)
Verify rows are the flattened tree nodes (root + Q nodes), in a fixed level-major order.
Build `qq_bias ∈ {0, −inf}^{q×q}`:
- keep the kernel's existing `causal=True` (blocks any row j>i, i.e. future rows), and
- set `qq_bias[i,j] = −inf` for j<i where node j is **not an ancestor of node i** (and 0
  where j is an ancestor-or-self). Combined with causal, row i attends to prefix + its
  ancestor path only = exact tree mask.
- The mask is a **runtime input buffer** (see §b for why that is graph-legal): its *shape*
  is fixed by the frozen tree (q=25), its *contents* (parent pointers) are written each
  step before graph replay from the drafter's produced topology.

### Infra reuse audit (our vintage)
- `grep -r "tree_attn|TreeAttention|spec_token_tree|tree_choices|is_tree" vllm/` → **ZERO
  hits.** Our fork (base `f1cf6b008`, mid-v0.25) has **no upstream EAGLE/Medusa tree-verify
  infrastructure** — no tree attention bias builder, no tree metadata, no tree rejection
  sampler. The chain verify assumes a causal K+1 triangle.
- **But `qq_bias` covers the kernel side entirely.** What we must add is host-side: a tree
  metadata struct + a `qq_bias` builder + the drafter tree rollout + a tree-aware accept
  step. None of this touches the triton kernels.

---

## (b) Width-graph plan (the gating item)

### Which kernel path serves q=25, and why the 18 ms anchor does NOT transfer for free
- The fast graphed chain verify (~18 ms) is the **3D split-KV small-q verifier**. It is
  gated by `can_use_small_q_3d_verifier(...)` which **hard-requires `1 < max_seqlen_q ≤ 8`**
  (`triton_unified_attention.py:38`). A q=25 tree **cannot use it as written** and falls to
  the 2D unified path — the ~70 ms eager path.
- Scratch invariant (`triton_attn.py:168-201`): `softmax_segm_rows = max(seq_threshold_3D,
  env_rows, max_num_seqs×(num_spec+1))`. Chain K4 @ max_num_seqs=24 → 24×5 = **120** rows
  (the deployed ROWS=120). A q=25 tree @24 seqs → 24×25 = **600** rows.
- **⇒ To land the tree verify in the fast split-KV verifier we must BOTH (1) raise the
  q-cap from 8 to ≥25, AND (2) grow scratch to ~600 rows** (memory + re-verify register/smem
  budget and that split-KV parallelism still holds at q=25). If instead we graph the 2D
  path at q=25, graphing removes only launch overhead (~5–6 ms of the 70 ms); the residual
  is KV-BW-bound compute with **no** split-KV, so graphed-2D cost is **unknown and plausibly
  ≫ 25 ms** — which would erase the prize. **This is the priced blocker; CEILING's
  "graphed → 18–25 ms" implicitly assumed the split-KV verifier is available at q=25.**

### Graph buckets & why fixed shape matters
- Serve already captures **16 FULL uniform-decode graphs at q=5**. The analogue is a small
  set of uniform-decode graphs at the tree width **q=25** (one per batch-size bucket B).
- A cuda graph records fixed kernel launches with fixed *shapes/grids*; **input data may
  change per replay**. So a graph at fixed `q=25`, fixed `B` works even though: KV length
  varies per step (`seqused_k` is an input tensor; the KV loop trip count is data-dependent
  inside the kernel — standard vLLM full-CG decode), and the **tree mask `qq_bias` varies
  per step** (it is an input buffer). This is exactly why a **fixed-shape** tree (fixed q,
  fixed per-level node counts) is required and why a **dynamic-per-step *topology* is still
  legal** as long as node counts per level are fixed (§d, M1).

### Heterogeneous-batch padding policy (where the mixed-CG lesson bites)
- The mixed-batch-fullcg lane found padded-bucket FULL capture **+43 ms @c20** — but that
  was **mixed prefill+decode** with padded buckets. A **uniform-decode** graph at q=25 is a
  different bucket; its capture cost is unmeasured (M3).
- The real padding trap here: a decode batch where **some seqs run trees (q=25) and some run
  chain (q=5)**. That batch matches no uniform bucket → either pad every seq to q=25 (verify
  is flat in q so per-seq *compute* is ~free, but scratch grows to B×25=600 and the
  `qq_bias`/KV-gather buffers grow, and short seqs waste rows) or run eager.
- **Policy: all-or-nothing tree per decode step during the first-speech window.** During
  first-speech (cold / low-c) every active seq is generating its first tokens, so a
  "**all decode seqs run the tree, or none do**" rule keeps the batch uniform at q=25 and
  avoids the padding tax entirely. Outside the window (or when a seq exits it), revert that
  seq's batch to chain-q=5. Mixed prefill+decode steps stay on the incumbent chain path
  (do NOT tree them — that is the +43 ms trap). **Quantified worst case if the policy is
  violated:** a batch of B seqs padded to q=25 pays 600-row scratch and B×25 mask/gather
  regardless of how many actually branch — i.e. the c20 mixed-CG penalty class. The policy
  exists precisely to never enter that regime.

---

## (c) Drafter tree rollout (fixed shape, wide-early informed by break data → REVISED by M1)

- Rollout is **EXACT**: the Gemma-4 MTP drafter is Q-only, KV-shared, `constant_draft_
  positions=True` (see `gemma4.py:47`, "All draft steps predict from the same position …
  positions and seq_lens must not advance"). CEILING verified the captured drafter chain is
  byte-identical to production `draft_tokens`, and tree branches are contamination-free, so
  a tree rollout over the same proposer is exact, not approximate.
- **Shape family = fixed per-level width, dynamic-within-level** (the widest graph-legal
  family): at each depth l keep exactly `W_l` nodes, chosen by best-first cumulative drafter
  log-prob among the children of the `W_{l-1}` kept parents. Fixes q and per-level counts
  (graph-legal); adapts *which* parent/token within a level (mask is the runtime buffer).
- **FROZEN SHAPE (M1, see RESULTS.md): `W = [6,6,6,6]`, D=4, 24 nodes, q=25 verify rows.**
  This is BALANCED, not wide-early-tapered. **The CEILING "shallow + bushy, taper deep"
  directive is refuted for the pass-savings objective** (M1 data): tapering the deep levels
  ([12,6,4,2] etc.) maximizes neither pass-savings nor E[acc], because saving the
  first-speech pass requires occasionally reaching depth 4, which needs width kept at deep
  levels. Break-position width still helps *E[acc]* marginally but not median passes.
- Rollout cost: D=4 draft steps, frontier sizes fixed [1→6→6→6] → 4 draft forwards, same
  depth as chain-K4 ⇒ **no added draft latency** (CEILING). Per-level top-W selection is an
  on-device `topk` (no host sync). Reuse the existing centroids CUDA graphs
  (`gemma4.py:_setup_centroids_cuda_graphs`, sizes 1..64) for the draft `get_top_tokens`.

---

## (d) Lossless tree acceptance (STRICT)

- **Greedy / temp-0 (primary, must be byte-identical):** the target forward over the tree
  produces, at every node, the target argmax of its continuation. Accept the **longest
  root-path all of whose edges match the target argmax at the parent node** (standard greedy
  tree verification). This is exactly the chain greedy-accept generalized to "pick the child
  that equals the parent's argmax, descend, repeat." Emitted tokens are precisely the target
  argmaxes along the accepted path + 1 bonus token from the deepest accepted node's argmax →
  **byte-identical to non-speculative greedy by construction** (the tree only ever proposes;
  the target argmax decides). Reject-and-stop at the first node whose token ≠ parent argmax.
- **temp>0:** standard stochastic tree acceptance (recursive rejection sampling along the
  best path: at each level accept child c with prob min(1, p_target(c)/p_draft(c)); on
  rejection sample from the residual and stop). This preserves the target distribution
  (lossless) exactly as chain rejection sampling does, applied per root-path.
- **Reuse:** our `rejection_sampler.py` already implements chain accepted/recovered/bonus
  semantics. The tree extension needs a "select best root-path then run the existing 1-D
  rejection along it" wrapper + tree metadata (parent index per node) to map the flat verify
  outputs back to paths. Tool-args safety is inherited (strict acceptance = zero flips).

---

## (e) KV / slot management for tree (verify) rows

- Chain K4 today: the K+1 verify rows are appended query rows; their KV is written into
  **scratch slots** and the 3D verifier consumes `(K+1)` scratch rows per active seq
  (invariant `max_num_seqs×(K+1)`; deployed ROWS=120). The verify rows are transient — only
  the *accepted* prefix is committed to the real KV cache (the accepted tokens are
  re-materialized at their true positions on the next step); rejected rows are discarded.
- Tree extension: verify rows = **25** per seq (root+24), all at the **same target position**
  (constant_draft_positions), each attending to prefix + ancestor path via `qq_bias`. KV for
  the 25 rows goes to scratch exactly as chain rows do; the invariant generalizes to
  `max_num_seqs×q_tree = max_num_seqs×25` (=600 @24 seqs) — **this is the same 600-row
  number as the graph-scratch item in (b); they are one budget.** After accept, commit only
  the accepted root-path tokens to the real KV cache (identical discipline to chain; the
  path is a linear chain of ≤4 tokens, so the commit is chain-shaped and reuses existing
  code). No change to block tables or paged layout — scratch rows are the only new KV state.

---

## Files touched (M2 estimate, all additive; base v5.3.1 lineage)
| area | file | change |
|---|---|---|
| tree metadata | `vllm/v1/spec_decode/` (new `tree.py`) | tree shape const [6,6,6,6], parent-index + qq_bias builder |
| drafter rollout | `vllm/v1/spec_decode/gemma4.py` / `llm_base_proposer.py` | per-level top-W tree rollout (behind env flag) |
| verify wiring | `vllm/v1/worker/gpu_model_runner.py` | build 25 verify rows + qq_bias + scratch slots; all-or-nothing tree policy per step |
| mask feed | `vllm/v1/attention/backends/triton_attn.py` | pass `qq_bias=tree_mask` (currently `None`) at the verify call site |
| 3D verifier cap | `triton_unified_attention.py:38` + `triton_attn.py:168` | raise `max_seqlen_q ≤ 8` → ≤ q_tree; scratch → `max_num_seqs×q_tree` |
| accept | `rejection_sampler.py` (+ tree wrapper) | best root-path selection → existing chain rejection along path |
| graph capture | serve config | uniform-decode graph bucket(s) at q=25 |

Env gate: `VLLM_WONDERFUL_TREE_MTP=0/1` (default OFF), fail-closed to chain-K4.

---

## §7. Blocker pricing + recommendation

**Feasibility of the build is GOOD** — the attention mask needs no kernel rewrite
(`qq_bias` exists), the rollout is exact, the accept is a wrapper over the existing
rejection sampler, and M1 froze a graph-legal shape that captures ~95% of the ceiling.

**The ONE gating unknown, now priced:** whether a q=25 uniform-decode verify runs at
~18–25 ms under a cuda graph. The fast 18 ms number is the **3D split-KV verifier capped at
q≤8**; reaching it at q=25 requires (i) raising that cap and (ii) growing scratch to
`max_num_seqs×25`=600 rows and re-validating register/smem occupancy + that split-KV still
parallelizes at q=25. The fallback (graph the 2D path at q=25) is unmeasured and plausibly
≫25 ms, which would flip the whole lane to NO-GO. The sister mixed-CG lane's +43 ms @c20 is
a caution flag on capture cost (though for a different, mixed bucket).

**Recommendation — INVERT the milestone order: run a cheap M3-first graph spike before the
M2 engine build.** Specifically, on box: force q=25 uniform-decode verify rows (dummy tree,
correctness irrelevant), extend the 3D-verifier q-cap + scratch, capture a FULL
uniform-decode graph at q=25 for B∈{1,10}, and measure (1) graphed step time vs the 70 ms
eager, (2) capture time + memory, (3) whether split-KV holds at q=25. **Gate:** graphed
q=25 verify ≤ ~25 ms AND capture cost tolerable → GREEN-LIGHT M2/M4 (build the tree machinery
for a real −15/−20 ms win). Graphed q=25 verify ≫ 25 ms OR capture as costly as mixed-CG →
**STOP: priced NO-GO**, tree-MTP stays dead for this serve exactly as CEILING predicted, and
the spike cost was ~1 GPU-hour instead of a multi-day engine build for an infra-gated prize.

This DESIGN.md + the M1 shape freeze satisfy the mandate's "STOP at DESIGN.md with the
priced blocker is a valid completion" — the blocker (3D-verifier q-cap extension + 600-row
scratch + unmeasured graphed-q25 cost) is concrete and the next action is a bounded 1-hour
spike, not a speculative build.
