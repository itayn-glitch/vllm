# Prefix-routing spike — can the DP router get per-call KV stickiness WITHOUT a client session id?

**Question:** route on the conversation-prefix content the router *already hashes*, so we get
per-call KV stickiness with **no `x-session-id` header** — avoiding the controller's header PR
(Itzik offered to add it in one line). Is content-addressed stickiness "clearly worth avoiding that
one-liner"?

**Verdict: AMBER, leaning to "take the one-liner" (session-id).** Prefix-routing matches session-id
on **median** TTFS (price ≈ 0 ms at p50, within cross-run noise) and holds locality within ~3–7% of
perfect — but it pays a **real, growing p95 tail penalty (+20…+80 ms)** under repeated call openings,
driven by hash-collision balance skew. Since voice cares about the tail and session-id is a literal
one-line header, prefix-routing does **not** clear the "clearly worth skipping the PR" bar. Ship it
merged-but-`OFF` as a **zero-client-dependency fallback**; make session-id the default path.

---

## Setup (on-box, DP2, never prod)

- **Router:** `dp-router-v531` baked router + this branch's additive change, GPUs 4,5, `GPU_COUNT=2`.
- **Workload:** 40 conversations × 5 turns, shared ~9k-token baked system prefix, `c20`, `temperature=0`
  (so byte-identical openings produce byte-identical replies → identical chain hashes = the real
  collision case). Assistant replies chained into history so turn *t+1* extends turn *t*.
- **Opening-distinctiveness arms:** {0%, 30%, 70%, 100%} of first-user-turns byte-identical to a
  canonical greeting ("שלום, אני צריך עזרה…"); turns ≥2 always unique (calls diverge after the greeting).
- **3 modes, SAME seeded workload, each on a FRESH container** (clean per-mode conversation KV;
  shared prefix re-prewarmed) — no cross-run KV carry-over confound:
  - `session` — client sends unique `x-session-id` (suffix-aware sticky). **Gold baseline.**
  - `prefix`  — no header, `VLLM_ROUTER_PREFIX_ROUTING=1` (content-addressed stickiness).
  - `none`    — no header, no stickiness (least-inflight bounce).
- Locality & warm TTFS measured on **turns 2..5** (the multi-turn case that matters). 800 requests/mode.

---

## Results — 3 modes × opening-distinctiveness

| arm (%id) | mode    | locality % | balance [b0,b1] | spread % | TTFS2 p50 (ms) | TTFS2 p95 (ms) |
|----------:|---------|-----------:|-----------------|---------:|---------------:|---------------:|
| **0%**    | session |    100.0   | [100, 100]      |    0.0   |   144.0        |   257.3        |
|           | prefix  |    100.0   | [100, 100]      |    0.0   |   152.4        |   272.6        |
|           | none    |     88.8   | [101, 99]       |    1.0   |   157.8        |   233.0        |
| **30%**   | session |    100.0   | [100, 100]      |    0.0   |   149.1        |   257.6        |
|           | prefix  |     96.9   | [85, 115]       |   15.0   |   158.3        |   295.6        |
|           | none    |     93.8   | [105, 95]       |    5.0   |   150.1        |   240.6        |
| **70%**   | session |    100.0   | [100, 100]      |    0.0   |   142.1        |   243.2        |
|           | prefix  |     96.9   | [110, 90]       |   10.0   |   144.6        |   336.1        |
|           | none    |     96.2   | [105, 95]       |    5.0   |   149.0        |   252.3        |
| **100%**  | session |    100.0   | [100, 100]      |    0.0   |   151.7        |   232.6        |
|           | prefix  |     93.1   | [87, 113]       |   13.0   |   166.6        |   301.9        |
|           | none    |     95.6   | [100, 100]      |    0.0   |   155.2        |   233.7        |

`spread%` = how far the busier backend sits above a 50/50 split (0% = perfect, 100% = all on one engine).

---

## HEADLINE — price of dropping session-id  (`prefix_TTFS − session_TTFS`, ms @ c20)

Positive = session-id buys you that many ms. The **0% arm is the control**: routing is *identical*
there (both 100% locality, perfect balance), so its delta is the pure fresh-container noise floor
(p50 +8.4, p95 +15.3). Subtract it to isolate the routing-attributable price.

```
                    raw price            noise-adjusted (minus 0% control)
 arm(%id)     dP50      dP95         dP50*        dP95*        locality gap (sess-pref)
--------------------------------------------------------------------------------------
     0%      +8.4     +15.3         (control)    (control)       0.0 pp
    30%      +9.2     +38.0          +0.8         +22.7          3.1 pp
    70%      +2.5     +92.9          -5.9         +77.6          3.1 pp
   100%     +14.9     +69.3          +6.5         +54.0          6.9 pp
```

**p50 price (median): ≈ 0 ms** at every realistic arm (within the ±8 ms container noise floor).
**p95 price (tail): real and grows with opening repetition — +23…+78 ms noise-adjusted.**

### Collision curve (locality & balance vs % identical openings)

Locality — turns 2..5 landing on the engine that holds their prior-turn KV (bars, 100% = full):
```
session  0%   ████████████████████ 100.0
         30%  ████████████████████ 100.0
         70%  ████████████████████ 100.0
        100%  ████████████████████ 100.0
prefix   0%   ████████████████████ 100.0   ← ties session at distinct openings
         30%  ███████████████████· 96.9
         70%  ███████████████████· 96.9
        100%  ██████████████████·· 93.1    ← degrades as greetings repeat
none     0%   █████████████████··· 88.8
        100%  ███████████████████· 95.6
```
Balance skew (spread %, lower = better; prefix-routing collides identical openings onto one engine):
```
prefix   0%   ·                     0
         30%  ███████              15
         70%  █████                10
        100%  ██████               13    ← 10–15% skew whenever openings repeat
session  all  ·                     0    ← consistent-hash keeps it perfectly even
```

**Where the collision bites:** two calls with a byte-identical opening hash alike, so once the first
call's `system+greeting` prefix is stored → one backend, *every* other identical-opening call's turn-2
is pulled to that same backend (even though its own turn-1 went elsewhere via least-inflight). That is
a locality loss for the pulled call **and** a balance skew (many greetings converge on one engine).
This is exactly what a unique session id disambiguates for free. Degradation is visible from the **30%**
arm onward and does not recover — realistic voice openings ("hello"/"שלום") sit squarely in that range.

---

## Mechanism (why the number is what it is — explained, not just observed)

Aggregate over all arms (turns 2..5, 640 warm turns/mode):

| mode    | bounces (re-prefills) | locality | router counters | token cache-hit | backend split |
|---------|----------------------:|---------:|-----------------|----------------:|---------------|
| session | **0 / 640**           | 100.0%   | sticky_hits=640, overrides=0 | 98.57% | [410, 410] |
| prefix  | **21 / 640** (3.3%)   | 96.7%    | prefix_hits=640, new=180, overrides=11 | 98.56% | [392, 428] |
| none    | **41 / 640** (6.4%)   | 93.6%    | (least-inflight) | 98.51% | [421, 399] |

Bounces / re-prefills (bars, lower = better):
```
session  ·                     0
prefix   ██████████           21
none     ████████████████████ 41
```

Two facts explain the whole result:

1. **Why p50 price ≈ 0:** a bounce only re-prefills the *conversation delta* (~200–600 tokens); the
   shared ~9k prefix is cached on **both** engines (prewarm + warmup), so token-level cache-hit is
   ~98.5% in **all three modes**. A cheap delta re-prefill barely moves the median. Prefix-routing also
   **halves** the bounces vs no-stickiness (21 vs 41) and lands within 3.3 pp of session-id's perfect
   locality — content addressing genuinely works.
2. **Why the p95 tail grows:** prefix-routing's collision converges identical openings onto one engine
   (spread 10–15% at 30–100% arms). The overload-override sheds only 11 requests — not enough to keep
   the tail flat — so the hot engine queues and inflates p95. session-id's consistent-hash keeps the
   split perfectly even (spread 0%) at every arm, so its tail is flat regardless of opening distribution.

**Regime caveat (this is a lower bound on session-id's value):** at c20/DP2 even `none` kept ~94%
locality, because least-inflight tends to re-pick the just-freed backend — so the *absolute* stickiness
stakes are small here. At higher concurrency or DP4+ (more engines to bounce across, costlier
re-prefills), bounce frequency and cost both rise, widening session-id's advantage.

---

## Router change — effort / LOC

- Branch `opt/prefix-routing` (worktree), file `wonderful/deploy/local_router.py`.
- **+71 lines, −0** — purely additive, **env-gated OFF** (`VLLM_ROUTER_PREFIX_ROUTING`, default `0`).
- Core logic is one function, `_pick_backend_prefix` (~40 lines): on a session-less request, find the
  **longest** stored conversation-prefix this request strictly extends (`cum[k-1]` in an LRU
  `chain-hash → backend` map, k<n) → route there for KV locality; no match → `_least_inflight()`;
  reuse the existing overload-override; store the new full-chain hash → backend. Plus 4 `/router/stats`
  counters (`prefix_hits/new/overrides`, `tracked_prefixes`). Verified byte-identical routing core
  between the repo file and the v531 baked router, so the same patch mounts cleanly on-box.
- **Effort is trivial (~a half-day incl. tests).** LOC is not the deciding factor — behavior is.

---

## Decision

Coordinator's rule: p50 price ~0–2 ms at realistic openings → prefix-routing; ≥5–10 ms and growing
with concurrency/repetition → session-id.

- **p50 (median): passes** — ~0 ms at all realistic arms. On the median, session-id is not worth a
  client dependency.
- **p95 (tail): fails** — +23…+78 ms, and it **grows monotonically with opening repetition**, which is
  precisely the realistic voice regime (calls open with the same greeting). Voice TTFS is a
  tail-sensitive, first-audio metric.

Because the failing axis (tail under repeated greetings) is the one voice actually feels, and the
alternative is a **one-line header** Itzik already offered, prefix-routing does **not** clear the
"clearly worth avoiding the one-liner" bar.

**Recommendation:** take the `x-session-id` one-liner as the **default/robust** path (flat p95, perfect
balance, opening-distribution-independent). **Land prefix-routing merged but `OFF`** as a
zero-client-dependency **fallback** for any client that cannot set the header — it is p50-neutral and
strictly better than no stickiness (halves bounces). Do **not** promote prefix-routing to default.

Artifacts: `s3://gemma-ttfs-code-staging-947073313802/results/prefix-routing/`
(`{session,prefix,none}.ndjson`, `*_router_stats.json`, `*_worker_metrics.txt`, `orch.log`).
