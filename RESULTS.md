# Adaptive-K — runtime-variable LINEAR MTP speculative depth with genuine draft-loop early exit

Lane: `adaptive-k` (owner=adaptk). Branch `opt/adaptive-k` off `deploy/router` (v5.3.1 lineage).
Box i-0bbef6150843abae0, single-engine profiling gpu3, DP2 A/B gpu0/1. Image `dp-router-v531`
(4207d4617252) + bind-mounted patch (3 files, drift-verified md5-identical base). NUM_SPEC=4.
Artifacts: S3 `results/adaptive-k/`.

## TL;DR / verdict
- **Steps 1–4 complete. Genuine draft-loop early exit IMPLEMENTED and PROVEN** — draft wall-time scales
  ~linearly with the runtime K (K0 0.11ms → K4 3.3ms; K0 = full skip), the novel capability the prior
  pw-grid lane could not achieve (it could only vary *verify* width, not *draft depth*).
- **Lossless confirmed**: greedy temp-0 output byte-identical across K∈{4,2,0} (hash `5d7edb317055`).
- **K*(B) profile table produced for BOTH objectives** (durable deliverable). The two objectives DIVERGE
  exactly as the brief anticipated: cost-per-accepted-token wants K4 (B≤4) → K3 (B≥8); TTFS is
  indifferent between K3/K4 at every B (within single-seed noise), K0/K2 dominated.
- **The c20 hypothesis ("smaller K at high B recovers TTFS") is NOT supported at the single-engine level.**
  The decode/verify step is weight+KV-BW-bound (~20ms flat for K0–K3), so cutting verify rows saves ~nothing;
  cutting draft depth also cuts accept-len, which *slows* first-speech. Net TTFS is a wash K3↔K4.
- **A/B verdict (DP2, step 5): REJECTED (honest).** Adaptive `0:4,8:3` vs static K4, warm c1/c8/c20 ×2 seeds,
  0 non-200: the c20 TTFS delta (−6 ms p50/p95, K3 engaged) is **inside the 2-seed noise floor** — proven by the
  c1/c8 control rungs (identical K4 both arms) swinging ±9 ms p50 / ±15 ms p95 — while **c20 total_p50 regressed
  +4.9%**. Reproduces the prior same-image DP2 K3-vs-K4 verdict (TTFS tie, K4 wins total). No promotion; the
  K*(B) table + working early-exit mechanism are the durable deliverables.

## Step 1 — genuine early exit (mechanism, IMPLEMENTED + VERIFIED)
The prod drafter is `Gemma4Speculator(AutoRegressiveSpeculator)`. The serial MTP draft loop is
`_multi_step_decode` (`autoregressive/speculator.py`), `for step in range(1, num_speculative_steps)`.
Prior finding (kanban DSD/pw-grid): MRv2 runs ALL serial draft passes regardless of any chosen k.

Implementation (default OFF ⇒ byte-identical to static NUM_SPEC):
- `adaptive_k.py`: import-time-cached per-engine **B→K profiled lookup table** (`VLLM_WONDERFUL_ADAPTIVE_K`,
  ascending `thr:k` pairs), optional hysteresis, no learned/confidence heuristic (per brief; acceptance
  autocorrelation ≈+0.16 is a weak predictor). `select_k(num_reqs, num_spec)` clamped to [0, num_spec].
- `propose()`: `k_rt = select_k(num_reqs, ...)`; K=0 returns before any draft forward (dynamic spec-off);
  K=1 skips the decode loop; else `_multi_step_decode(..., active_k=k_rt)` runs only `k_rt` steps.
- Draft-side CUDA graphs are captured at `decode_query_len=1` and **replayed per step**, so fewer steps =
  fewer replays — genuine early exit needs NO new draft-side capture.
- `model_runner.py` (both async-`_run_pending_spec_proposal` and sync paths): verify width communicated via
  `num_draft_tokens_per_req = [k_rt]*n`. Full-width `draft_tokens` still returned (keeps the fixed-width
  `req_states.draft_tokens` assignment valid).

**Proof (per-step timing, `VLLM_WONDERFUL_SPEC_TIMING`, `sample_direct_spec_proposal` median ms):**

| draft_ms | B=1 | B=4 | B=8 | B=12 |
|---|---|---|---|---|
| K0 | 0.11 | 0.11 | 0.11 | 0.11 |
| K2 | 1.74 | 1.96 | 2.37 | 1.95 |
| K3 | 2.48 | 2.73 | 2.75 | 2.75 |
| K4 | 3.25 | 3.56 | 4.72 | 3.56 |

Draft wall-time scales ~linearly with the K actually used; K0 ≈ 0 (whole draft skipped). Corroborated by
per-position acceptance collapsing exactly at the truncation depth (K3 ⇒ pos3 accept-rate 0.00; K2 ⇒ pos2/3
→ 0), i.e. positions ≥ k_rt are no longer drafted. **Early exit confirmed.**

## Step 2 — per-K CUDA graphs / verify-row buckets (observed)
Capture (single engine, NUM_SPEC=4): target model **16 FULL uniform-decode graphs at q=num_spec+1=5** + 31
PIECEWISE; speculator 31 prefill-PIECEWISE + 16 prefill-FULL + **3 decode-FULL (query_len=1)**. Total
capture 13 s / 0.54 GiB.

Key consequence: FULL uniform-decode graphs exist only at the serve's q=5 bucket. A runtime-reduced verify
(q=k_rt+1<5) has no FULL graph and falls to **PIECEWISE (~6 ms/step tax), not eager** — bounded, not a cliff.
Distinct per-K FULL verify graphs would require warmup to exercise each q∈{1,3,4,5}; not built, because (see
step 3) the verify step is **weight/KV-BW-bound**, so verify-row reduction is immaterial and a padded-bucket
FULL capture was already REJECTED by the sister mixed-batch lane (+43 ms @c20). Attention dispatch handled all
q∈{1,4,5} with no split-1/num_splits interaction (triton_attn.py:904 untouched).

## Step 3 — profile matrix (single engine, warm ~9.6k prompt, 60 req/cell, 1 seed)

**TTFS p50 (ms):**

| | B=1 | B=4 | B=8 | B=12 |
|---|---|---|---|---|
| K0 (spec off) | 206 | 301 | 397 | 420 |
| K2 | 154 | 209 | 264 | 312 |
| K3 | 131 | 202 | 242 | 317 |
| K4 | 136 | 176 | 258 | 290 |

**accept-len (incl bonus)** — B-invariant, sub-linear in K: K0 1.01 / K2 2.74 / K3 3.3–3.4 / K4 3.95–4.04
(K4 matches kanban 3.84/4). K4 buys only ~+0.6 tokens over K3.

**target-forward p50 (ms)** — the decode/verify step: ~17.8 (B1) → ~20 (B≥4) FLAT for K0/K2/K3; **only K4
inflates at load (B8 27.0, B12 32.0)**. Verify is weight/KV-BW-bound; q-row count is second-order except K4-at-load.

## K*(B) table — BOTH objectives

**cost-per-accepted-token (ms) = (draft_ms + target_ms) / accept_len:**

| | B=1 | B=4 | B=8 | B=12 |
|---|---|---|---|---|
| K2 | 7.13 | 8.19 | 8.31 | 8.05 |
| K3 | 6.00 | 7.01 | 6.97 | 6.83 |
| K4 | 5.30 | 5.96 | 8.01 | 9.00 |

| objective | K*(B=1) | K*(B=4) | K*(B=8) | K*(B=12) |
|---|---|---|---|---|
| **cost-per-accepted-token** (throughput) | K4 | K4 | **K3** | **K3** |
| **TTFS** (first-speech) | K3/K4 tie | K4 | K3/K4 tie | K4 |

- Throughput objective: crossover at B≈6–8 — K4 best when draft is cheap (low B); K3 best at load where
  K4's verify inflates. This is the profiled policy for the A/B: `0:4,8:3`.
- TTFS objective: **no exploitable structure** — K3 and K4 trade within ~15 ms (single-seed noise); spec-off
  (K0) is decisively worst at every B (+50–190 ms — fewer tokens/step to reach 24-char first-speech).
  Confirms K6-helped-TPOT-not-TTFS prior; here the analog is K3-helps-throughput-not-TTFS.

## Step 5 — DP2 A/B (static K4 vs adaptive `0:4,8:3`), through router (gpu0/1, image dp-router-v531 + bind-mount)
Both arms: DP2 through the sticky router, warmup baked, NUM_SPEC=4, 2 seeds × 100 req, warm (`--cache-profile off`).
BASE = adaptive OFF (static K4 = shipped v5.3.1 config, byte-identical disabled path). ADAPT = `VLLM_WONDERFUL_ADAPTIVE_K=0:4,8:3`
(both DP2 engines logged `Adaptive-K ENABLED: table=[(0,4),(8,3)]`). At DP2 the per-engine seq count ≈ c/2, so the K3
band engages at c≳16 (c20 → ~10/engine ⇒ K3; c8 → ~4/engine ⇒ K4; c1 → K4).

**Warm TTFS p50 (ms), mean of 2 seeds:**

| rung | which K runs | BASE K4 | ADAPT | Δ p50 | Δ p95 | Δ total_p50 |
|---|---|---|---|---|---|---|
| c1  | both K4 (control) | 99.5 | 99.6 | +0.0 | **+10.6** | +11.2 |
| c8  | both K4 (control) | 161.8 | 153.2 | −8.7 | **+15.3** | +4.3 |
| c20 | ADAPT→K3 (~10/eng) | 231.0 | 224.9 | −6.1 | −6.5 | **+17.1 (+4.9%)** |

0 non-200 across all 12 warm cells, both arms.

**VERDICT: REJECTED (honest, with data) — not a robust TTFS win.** The decisive control: at **c1 and c8 the two
arms run the identical K4 config** (DP2 per-engine seq count <8, below the K3 threshold), yet they swing **±8.7 ms
p50 / ±15 ms p95** from seed noise alone. The c20 TTFS improvement (−6.1 ms p50 / −6.5 ms p95) is therefore
**inside the demonstrated 2-seed noise band**, not a distinguishable signal — while **c20 total_p50 REGRESSED
+17 ms (+4.9%)** (K3's lower accept-len ⇒ more decode steps to finish the turn). This reproduces the prior
same-image DP2 K3-vs-K4 verdict (WARM-TTFS tie, K4 wins total) — reducing draft depth under load does not buy
robust TTFS and costs turn-latency. Gate (≥5 ms p50 @c20 AND p95 not worse AND c1 not regressed >2 ms AND
cold/tools clean): the p50/p95/c1 sub-conditions nominally pass, but the win is noise-indistinguishable and
total regresses ⇒ **PROMOTE-CANDIDATE NOT justified.** A 3–4 seed re-run could tighten this, but the total-latency
regression + prior static-ladder evidence make a real TTFS win unlikely.

**Tool P0 (adapt arm `0:4,8:3`, c8, 60 req): CLEAN** — 60/60 200s, **12/12 tool requests streamed tool_call
deltas**, 0 errors, tool-TTFT p50 173 ms. Adaptive-K does not disturb the tool-call path (independent of draft depth).

## Honest caveats
- Single-engine profile = 1 seed, 60 req/cell — good for the K-ordering + mechanism, noisy at ±15 ms for
  the TTFS K3↔K4 tie. The DP2 A/B (2 seeds, 100 req) is the decisive TTFS test.
- Verify-width propagation via `num_draft_tokens_per_req` was ambiguous in sparse SPEC_TIMING logs; but it is
  **immaterial** because the decode step is weight/KV-BW-bound (target_ms flat K0–K3). The draft-compute cut
  (proven) is the only real lever, and its ceiling is small (~1 ms/step/K-reduced).
- K5/K6 not re-measured (exceed prod NUM_SPEC=4; ROWS=168 needed); prior static-ladder already showed K5/K6
  dead for TTFS.
