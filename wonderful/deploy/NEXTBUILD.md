# NEXTBUILD — Itzik's next-image requests (renames + param acceptance + warmup-bake fix)

_Lane: nextbuild-itzik, 2026-07-13. Branch `feat/nextbuild-itzik` (off `audit/prod-readiness`
= v5.3/v5.3.1 deploy-source lineage; local only, bundled to S3). Verification ran ON-BOX ONLY
(dp-router-v531 image, GPUs 2/3, owner=nextbuild) — the production endpoint was never touched._

## 1. Change list for the next bake (files + env/flags)

All changes are in `wonderful/deploy/` on branch `feat/nextbuild-itzik` (3 commits:
`de49235ec` rename+tests, `20cacdc22` warmup source, `e659af2a1` reasoning-parser knob).
They are config/packaging-only — NO engine code changes; the perf-neutrality argument is
structural (same engine, same flags except the added served name).

| file | change |
|---|---|
| `serve-entrypoint.sh` | `--served-model-name` now passes BOTH names: **`wonderful/gemma-4-31b-it` (primary) + `wonderful/gemma-ttfs` (back-compat alias)**, via space-separated `SERVED_MODEL_NAME` (word-split into vLLM's nargs=+ flag). Also: optional `REASONING_PARSER` env knob (A/B only, default OFF — see §4 thinking). |
| `Dockerfile.gemma-vllm` | bakes `ENV SERVED_MODEL_NAME="wonderful/gemma-4-31b-it wonderful/gemma-ttfs"` (kept in sync with entrypoint `:-` default). |
| `local_router.py` | `SERVED_MODEL_NAMES` list parsing; primary (first) name used as the `/v1/models` fallback for prewarm. Router remains a byte-passthrough for request bodies — it never validates the `model` field, so both names work through it by construction. |
| `test_local_router.py` | +6 tests: dual-name defaults/env parsing, model-name-agnostic routing, real-socket byte-identical passthrough of `top_p`/`top_k`/`temperature`/`chat_template_kwargs`/`tools` for both names. **88 pass** (4 macOS-only skips). |
| `warmup/clalit-ofir-agent-raw.txt` | NEW warmup bake source: Clalit ofir_agent prompt **with the controller's `languageStickinessDirective` appended** (`systemPrompt + "\n\n" + directive`, byte-verified against the Go constant in `wonderful-controller common/llmflow/realtime/providers/custom/internal/provider.go`). |
| `warmup/render_warmup_prompt.py` | NEW reproducible render+verify script (chat-template rendering, literal `<bos>` kept, measured common-prefix assertion). Run inside the image at bake time; output goes to `/opt/wonderful/warmup-prompt.txt`. |

**Back-compat / rollback:** existing callers using `wonderful/gemma-ttfs` keep working
(alias registered in `/v1/models`, accepted in request `model`). Drop the alias in a later
build once all callers migrated. Env-only rollback: set
`SERVED_MODEL_NAME="wonderful/gemma-ttfs"` at deploy (no image rebuild).

Everything else in the bake = the current promote-candidate lineage decision (v5.3.1, or v6
if the user approves the FA4 arm — these deploy changes rebase cleanly onto either since
they touch only entrypoint/router/Dockerfile ENV + a new warmup dir).

## 2. Together-side steps (user's deploy lane)

The **deployment slug** `wonderful-gemma-m7-h100-dp2` → `wonderful-gemma` is Together-side
config, NOT in our image. Our current deployment was created by pushing to
`registry.together.xyz/proj_cy2hgkbm4pcwewo1cpvau/wonderful-gemma-m7-h100-dp2:<tag>` and
deploying via `tg beta jig push` (see `.cache/together-image-handoff.md`) — the slug is the
registry repository / deployment-request name, so the rename is a Together-side operation:

1. **Ask Together (or check `tg beta jig`) whether an in-place deployment rename is
   supported.** If NOT (likely), the procedure is: create a NEW deployment `wonderful-gemma`
   from the same image tag + same model volume + same env (**`METRICS_TOKEN` secret env is
   REQUIRED** — the image fails startup without it; `GPU_COUNT=2`, health `/health`, port
   8000), verify prewarm-gated `/health` 200 + smoke on the new URL, cut clients over to
   `api.together.ai/v1/deployment-request/wonderful-gemma/v1`, then retire the old
   deployment. The prewarm gate makes this safe: the new deployment refuses traffic until
   its prefix cache is warm.
2. **Keep the old URL alive during transition** (both deployments can run briefly — note
   2× GPU cost while both are up) or coordinate an atomic client cutover; the model-name
   alias in the image means client configs can migrate `model` and `base_url` independently.
3. **Gateway/serving-path caveat (measured history):** the EU head-to-head measured our
   `api.together.ai/v1/deployment-request/...` path at a **~40 ms worse network floor**
   than the reference deployment's dedicated subdomain (reused-TTFB 74.3 ms vs 32.0 ms,
   kanban 2026-07-13). The slug rename keeps the same `api.together.ai` gateway, so no
   change expected — but if Together offers a **dedicated subdomain** while re-creating the
   deployment, that is worth requesting: it is a measured ~40 ms TTFS win for every request.
   Conversely, verify after the rename that the serving path did NOT change class (one
   `curl -w` TTFB comparison old-vs-new URL before cutover).
4. Datadog scrape + 8 monitors: if the deployment is re-created, re-point the OpenMetrics
   scrape endpoint and monitor scopes at the new deployment name.

## 3. Warmup-prefix bake — production parity fix (from itzik-calls DIAG)

**Problem (confirmed in `results/itzik-calls-diag/DIAG.md`):** the baked prefix only ever
matched benchmark-shaped traffic. Real app traffic renders per-agent system prompts from DB
blocks (`prompt_manager.BuildPrompt`) and the controller transport **appends a
`languageStickinessDirective` to every custom-provider system prompt**
(`injectLanguageStickiness`: `systemPrompt + "\n\n" + directive`). The v5.2/v5.3 bakes had
neither the real agent prompt (for non-Clalit agents) nor the directive.

**What this build fixes:** the bake source now reproduces the transport-layer form for the
Clalit ofir_agent: raw prompt + `"\n\n"` + the directive (byte-verified against the Go
constant), chat-template-rendered by `render_warmup_prompt.py` with a measured
common-prefix assertion against a production-shaped chat request. On-box measurement: see
§5 (render report). Note the directive and prompt-based-tools are END-appended, so the
position-0 prefix survives them; the bake now matches up to (and including) the directive.

**Honest limits, documented:**
- **Parity was verified against the controller-code-derived rendering**, not a captured
  real request (none available to this lane — Datadog/prod-DB are walled; the DIAG export
  request stands). If/when a captured request arrives, run `render_warmup_prompt.py`'s
  comparison against it before trusting the bake.
- **Fragility:** ANY edit to the agent's prompt blocks in the app DB silently breaks the
  bake (prefix diverges at the edit point; before it, tokens still hit). There is no
  signal — cache-hit% just drops. Mitigation now: the `cache_hit_decline` Datadog monitor
  (server-side `vllm:prefix_cache_*`) is the alarm for a rotted bake.
- **Durable mechanism (proposal, next+1):** stop baking a static file. Options, cheapest
  first: (a) `WARMUP_PROMPT_*` supplied at deploy time from the controller's actual
  rendered prompt (deploy pipeline calls a controller endpoint / CLI that renders
  BuildPrompt+directive for the target agent and injects it as env/volume — bake becomes a
  deploy artifact, not an image artifact); (b) a **first-request-learns-prefix warmup
  mode** in the router: on the first N chat requests, extract the system-prefix tokens and
  re-fire them at every OTHER backend (self-healing, agent-agnostic, no controller
  coupling; small change to `local_router.py`, ~1 extra request per backend per prefix);
  (c) multi-prefix warmup file list (one per agent). Recommend (b) as the durable answer +
  keep the static bake for first-deploy cold-start.
- **Multi-agent story:** one bake covers ONE agent's prefix. If multiple agents share the
  endpoint, agents other than the baked one get zero bake benefit on their first turn per
  engine (steady-state prefix caching still works per-agent once traffic has warmed each
  engine — the 100k-session LRU and per-engine prefix cache handle that); only option (b)
  or (c) above covers N agents at (re)start.
- **Thinking interaction (new finding):** `enable_thinking=true` requests render
  `<|turn>system\n<|think|>\n...` — the token prefix diverges from the non-thinking bake at
  ~position 2. If thinking-enabled traffic becomes real, it needs its own warmup entry
  (another argument for (b)/(c)).

## 4. Parameter verification matrix (on-box, v531 DP2 through router)

Setup: `dp-router-v531` image + the next-build entrypoint/router overlay mounted, DP2 on
GPUs 2/3 through the sticky router (`:28100`), baked 11k warmup, K=4 MTP. Raw:
`results/nextbuild-itzik/{matrix_phase1.json,phase1.log,tprobe.json,phase3.json}`.

| param | accepted (no 400/422) | actually plumbed to sampling | MTP-spec-safe (K4) | tool-path safe |
|---|---|---|---|---|
| `temperature` | ✅ 200 at 0 / 1.5 / 1.6 / 2.0 | ✅ temp=0 byte-deterministic ×2; temp=1.6 open-ended: 3/3 distinct samples, all ≠ greedy | ✅ (below) | ✅ streamed `get_weather({"city":"Paris"})` at temp 0 AND 0.7 |
| `top_p` | ✅ 200 | ✅ temp=1.5 + `top_p=0.001` collapses to the exact greedy text | ✅ 8×256tok @ temp1/top_p0.9: 0 non-200, outputs coherent | ✅ (same tool call with top_p=0.9) |
| `top_k` | ✅ 200 | ✅ temp=2.0 + `top_k=1` collapses to the exact greedy text | ✅ (same stochastic batch) | ✅ (same tool call with top_k=40) |
| `thinking` | ✅ every form 200: `chat_template_kwargs{enable_thinking:t/f}`, `reasoning_effort` none/low, unknown kwargs, unknown top-level fields | ✅ template-level: enable_thinking flips prompt tokens 39→37 and output 19→154 tok (thought channel emitted) | ✅ thought generation ran under MTP with no anomalies | ✅ tool call unaffected; with reasoning parser engaged, tool SSE still emits `get_weather` |

**MTP spec-decode telemetry under stochastic sampling** (temp=1.0/top_p=0.9, 8×256 tok):
`vllm:spec_decode` deltas = 469 drafts / 1876 draft tokens / 875 accepted →
**1.87 accepted-per-draft ≈ accept-len 2.87 incl. bonus — the normal K4 warm class**;
stochastic rejection sampling is healthy, outputs coherent, 0 errors.

**Dual model names (same run):** `/v1/models` → `['wonderful/gemma-4-31b-it',
'wonderful/gemma-ttfs']` (new name primary); both names 200 with byte-identical greedy
output; unknown model → 404. Serve-args log line proves the flag:
`'served_model_name': ['wonderful/gemma-4-31b-it', 'wonderful/gemma-ttfs']`.

**Note on the one initially-failed probe:** at temp=2.0 the constrained "list the primes"
prompt still returned the greedy text 3/3 — that is the model's `generation_config`
defaults (top_p/top_k) truncating the flattened tail on a near-deterministic answer, not a
plumbing failure; the open-ended re-probe (temp=1.6, top_p=1, top_k=-1) diverged 3/3.

### What "thinking" means for this endpoint (evidence-based)

- **The Gemma-4-it chat template DOES support thinking** via the standard vLLM
  `chat_template_kwargs: {"enable_thinking": true|false}` mechanism
  (`chat_template.jinja`: injects `<|think|>` into the system turn when enabled; when
  disabled/default it appends a pre-closed empty `<|channel>thought\n<channel|>` to the
  generation prompt so the model skips thinking).
- **`reasoning_effort` is also accepted** (OpenAI-style; our vLLM vintage maps any value
  ≠"none" to `enable_thinking=true` unless the user set it explicitly). The Wonderful
  controller already sends `reasoning_effort:"low"` on every custom-provider request and
  can send `chat_template_kwargs:{"enable_thinking":false}` (its
  `DisableThinkingModeChatTemplate`), so BOTH app-side knobs are accepted by the endpoint.
- Unknown `chat_template_kwargs` keys are silently filtered (no 400); unknown top-level
  fields are ignored (`extra="allow"`), so nothing the app sends can 400 on this axis.
- **Without a reasoning parser configured (current + recommended default):** thinking
  content streams as ordinary `content` deltas (raw `<|channel>thought` markers included) —
  callers who enable thinking must parse/strip the channel themselves.
- **With `--reasoning-parser gemma4`** (exists in our fork; exposed as the new
  `REASONING_PARSER=gemma4` env A/B knob): thinking streams as `reasoning_content` deltas,
  separated from `content`. **Do NOT bake it on:** the lazy-parser guard (`60ec09593`)
  engages the per-token parser for EVERY streamed request when a reasoning parser is
  configured — the exact v5 warm-TTFS regression class (+22–43%). If Itzik needs
  `reasoning_content` SSE, either accept that tax after a version-bench, or fund a small
  engine change to engage the reasoning parser per-request (only when the request actually
  enables thinking) — mirroring what the lazy-parser fix did for tools.
- **Perf/caching note:** thinking-enabled requests change the token prefix at ~position 2
  (see §3) and spend completion tokens on the thought channel before any speech — thinking
  is OFF by default and should stay off for voice TTFS.

## 5. On-box evidence

- **Warmup render parity (in-image, CPU):** `render_report.json` —
  `{"chat_prefix_tokens": 11130, "bake_tokens": 11115, "common_prefix_tokens": 11115,
  "common_prefix_pct": 99.87}` — the directive-appended bake matches a production-shaped
  chat request for its ENTIRE length (only the user-turn/generation-prompt tokens differ).
  Contrast: a bake without the directive diverges at the directive insertion point; a raw
  (unrendered) bake matches 0%.
- **Thinking SSE, no reasoning parser (current prod config):** thought streams as ordinary
  `content` deltas — first deltas literally `{'content': 'thought\n*   Task...'}`; the
  NON-stream response returned empty `content` with all 154 completion tokens spent in the
  thought channel. Verdict: **without a parser, thinking mode is accepted but not usable**
  (raw channel text / empty content).
- **Thinking SSE, `REASONING_PARSER=gemma4` (phase-3 single engine, parser engagement
  proven in serve args):** non-stream returns `message.reasoning` (full thought) + clean
  `message.content` ("9.9 is larger…"), `finish_reason: stop`; stream = 56 `reasoning`
  deltas followed by 9 `content` deltas. NOTE this vintage's field name is
  **`reasoning`/`delta.reasoning`** (not `reasoning_content`) — callers must read that
  key. Also: thinking needs a real `max_tokens` budget (a 220-token cap died inside the
  thought; 276 tokens total were needed for this toy question).
- Full logs/JSON at `s3://gemma-ttfs-code-staging-947073313802/results/nextbuild-itzik/`
  (`matrix_phase1.json`, `matrix_phase2.json`, `phase3.json`, `tprobe.json`,
  `render_report.json`, `phase1.log`, `phase2.log`, `stage/` = exact scripts+files used,
  `nextbuild-itzik-e659af2a1.bundle` = the branch; prerequisite bundle
  `git-bundles/audit-prod-readiness-v53-abfa5e192.bundle`).
- Ops: GPUs 2/3 atomically claimed (owner=nextbuild) after polling the contended locks,
  containers removed, locks released at 0 MiB. No production traffic at any point.

## 6. What's left for the user's Together lane

1. Decide base image for the bake (v5.3.1 vs v6/FA4 — decision memo in
   `results/v6-build/RESULTS.md`), then rebuild with the `feat/nextbuild-itzik` deploy
   overlay (3 commits; bundle at `results/nextbuild-itzik/` on S3).
2. Bake-time: run `warmup/render_warmup_prompt.py` inside the image and place the output at
   `/opt/wonderful/warmup-prompt.txt` (same location/env as v5.3).
3. Together-side: deployment rename per §2 (support ticket / new deployment + cutover;
   METRICS_TOKEN env; consider asking for a dedicated subdomain — measured ~40 ms).
4. Client comms: new URL + new model name `wonderful/gemma-4-31b-it`; old model name keeps
   working until the alias is dropped.
5. Optional: decide on the durable warmup mechanism (§3 proposal b) and the
   `reasoning_content` SSE question (§4) — both need product input.
