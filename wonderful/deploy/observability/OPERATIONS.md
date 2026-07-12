# Gemma TTFS serving — observability operations

Scope: the **dp-router** (`wonderful/deploy/local_router.py`) + the **voice-agent
client** instrumentation (`dd_instrumentation.py`). vLLM-side metrics (KV/DRAM
offload, engine internals) are owned separately and are exposed *through* the
router's aggregated `/metrics` with a `backend` label — this doc does not
redefine them.

## 1. Scraping the router

The router (listening on Together's `:8000`) exposes three ops endpoints:

| Endpoint        | Auth | What it is |
|-----------------|------|------------|
| `/health`       | none (by design — LB probes) | 200 only when every backend is healthy AND the prewarm gate is ready; else 503. Used by Together's LB. |
| `/router/stats` | `X-Metrics-Token` (v5.3+) | JSON: per-backend inflight, assigned-session counts, stickiness counters, errors, prewarm snapshot. Human/debug view. |
| `/metrics`      | `X-Metrics-Token` (v5.3+) | **Aggregated Prometheus.** Router-native counters + every DP backend's own `/metrics`, each sample relabeled with `backend="<idx>"`. |

Scrape `/metrics` with the Datadog Agent's OpenMetrics (Prometheus) check.
Recommended check config (namespace `gemma_router`):

```yaml
# datadog agent conf.d/openmetrics.d/conf.yaml
instances:
  - openmetrics_endpoint: http://<router-host>:8000/metrics
    namespace: gemma_router
    metrics:
      - "router_*"          # router-native
      - "vllm:*"            # backend passthrough (already carries backend="i")
    headers:
      X-Metrics-Token: "<METRICS_TOKEN>"   # v5.3+: ops endpoints are authenticated
    timeout: 10          # must stay > 5s: a hung backend costs the aggregator
                         # up to 3s before it emits backend_up=0 for it
    # backend label is preserved as a Datadog tag automatically
```

### Operational-endpoint auth (v5.3+)

`/metrics` and `/router/stats` require **`X-Metrics-Token: $METRICS_TOKEN`**
(primary header — Together's public gateway consumes `Authorization: Bearer
<together-key>`, so an external scraper cannot reuse Authorization) or
`Authorization: Bearer $METRICS_TOKEN` (fallback for direct/dev access, e.g.
an in-container or same-host scraper that does not traverse the gateway).
Without a valid token they return **401**. `/health` is deliberately
unauthenticated (platform LB probes), and `/v1/*` is untouched (guarded by
the platform's own auth).

Fail-closed: when `PREWARM_REQUIRED=1` (the production marker, baked into
the image) and `METRICS_TOKEN` is unset, the router **refuses to start**.
Dev mode (`PREWARM_REQUIRED=0`) keeps warn-and-open behavior.

Scrape paths: if scraping EXTERNALLY through Together's public gateway, send
both headers — `Authorization: Bearer <together-key>` (gateway) and
`X-Metrics-Token: <METRICS_TOKEN>` (router). If Together offers a private
per-replica scrape path or an in-container Datadog agent, prefer that (no
gateway hop, no double auth; `X-Metrics-Token` alone suffices).

Datadog name mapping (OpenMetrics v2, NO rename mapping configured): the raw
exposition name is kept and prefixed with the namespace; non-alphanumerics
(the `vllm:` colon) become `_`; `*_total` counters submit as `.count`.
Examples: `router_requests_total` -> `gemma_router.router_requests.count`,
`router_backend_up` -> `gemma_router.router_backend_up`,
`vllm:num_requests_waiting` -> `gemma_router.vllm_num_requests_waiting`,
`vllm:prefix_cache_hits_total` -> `gemma_router.vllm_prefix_cache_hits.count`.
The monitor JSONs in `alerts/` use these derived names. **Final validation
requires one real ingestion round post-deploy** (the synthetic alert test
below): check the actual metric names in Datadog's metric summary and adjust
the monitors if your Agent version maps differently.

### Aggregation semantics (important)

`/metrics` **relabels, it does not merge**. Each backend's samples are re-emitted
verbatim with a `backend="<idx>"` label added as the first label; histogram
buckets, `_sum`, `_count` are kept per-backend and are **never summed** across
replicas (summing histograms across replicas is incorrect and would corrupt
percentiles). HELP/TYPE lines are emitted once per family. To get a fleet view,
aggregate in Datadog/PromQL across the `backend` tag with the correct function
(e.g. `sum by (le)` on `_bucket` for a fleet histogram), not at scrape time.

If a backend's `/metrics` scrape fails, its samples are omitted and
`router_backend_up{backend="i"} 0` is emitted so you can alert on partial
scrape loss.

## 2. Metric reference

### Router-native (on `/metrics`)

| Metric | Type | Meaning |
|--------|------|---------|
| `router_up` | gauge | Router process serving (always 1). |
| `router_gpu_count` | gauge | Number of DP backends. |
| `router_requests_total{backend}` | counter | Requests proxied to each backend. |
| `router_inflight{backend}` | gauge | In-flight proxied requests per backend. |
| `router_errors_total{kind,code}` | counter | `kind=upstream` (backend returned >=400, `code`=status) or `kind=proxy` (router could not reach backend, `code=502`). Placeholder `kind=none,code=0` = 0 when no errors yet. |
| `router_sticky_hits_total` | counter | Sticky sessions kept on their backend (conversation suffix extends). |
| `router_suffix_miss_moves_total` | counter | Sticky sessions **moved** on a suffix/affinity miss (reset/rewrite -> zero locality). |
| `router_new_sessions_total` | counter | Brand-new sessions bound to a backend. |
| `router_overrides_total` | counter | Sessions **rebound** off their hashed backend by the overload guard. |
| `router_tracked_sessions` | gauge | Sessions currently in the affinity map. |
| `router_prewarm_ready` | gauge | 1 = gate grants readiness; 0 = /health held at 503. |
| `router_prewarm_state{state}` | gauge | One-hot over `pending/running/done/skipped/failed/timeout`. |
| `router_prewarm_failures_total` | counter | Terminal prewarm failed/timeout transitions since start. |
| `router_backend_up{backend}` | gauge | 1 = backend `/metrics` scrape ok, 0 = failed. |
| `router_stream_aborts_total{reason}` | counter | Mid-stream client HARD-aborts (headers already sent, upstream failed/stalled): the router closes the client connection without the terminating chunk so SDKs raise an error instead of accepting a truncated 200. `reason` in `upstream_timeout` (sock_read hit) / `upstream_error`. |

Stickiness reading: **hits** = `sticky_hits`, **misses** = `suffix_miss_moves`,
**rebinds** = `overrides`. A rising miss/rebind rate with a falling cache-hit %
is the signature of affinity churn.

### Client-side (Datadog dogstatsd, from `dd_instrumentation.py`)

Emitted by the voice-agent client around each streaming completion. Tags:
`service`, `env`, `model`.

| Metric | Type | Meaning |
|--------|------|---------|
| `gemma.voice.ttft_ms` | distribution | Time to first streamed token. |
| `gemma.voice.ttfs_ms` | distribution | Time to first **speakable** chunk: earliest of 24 chars accumulated OR a sentence/clause boundary (incl. Hebrew sof-pasuq `׃`) — matches the serving harness definition. |
| `gemma.voice.tool_latency_ms` | distribution | Tool round-trip wall time (caller marks start/complete). |
| `gemma.voice.total_latency_ms` | distribution | Wall time until the stream is exhausted. |
| `gemma.voice.cache_hit_pct` | gauge | `cached_tokens / prompt_tokens * 100` from usage. **Together strips `usage.cached_tokens` (None) — do not alert on this in prod; the cache-hit alert uses server-side `vllm:prefix_cache_*` instead.** |

A ddtrace span `gemma.voice.completion` carries the same values as span metrics
+ `session_id`. Everything degrades to a **no-op** if ddtrace / the Datadog
agent are absent (or `GEMMA_VOICE_DD_DISABLE=1`) — the math still runs so the
caller can log it, but nothing is emitted and nothing raises.

Client usage:

```python
from dd_instrumentation import VoiceAgentInstrumentor, instrument_stream

instr = VoiceAgentInstrumentor(service="gemma-voice-agent", env="prod")
with instr.trace_completion(session_id=sess, model=model) as rec:
    stream = client.chat.completions.create(
        ..., stream=True, stream_options={"include_usage": True})
    for chunk in stream:
        rec.observe_openai_chunk(chunk)
        # ... forward delta to TTS ...
    # rec.mark_tool_call_start() / rec.mark_tool_call_complete() around tools
# span + gemma.voice.* metrics emitted here
```

## 3. Alerts (`alerts/*.monitor.json`)

Datadog monitor JSON, importable via `POST /api/v1/monitor` or as a
`datadog_monitor` Terraform resource (see below). Thresholds are justified from
measured baselines: warm TTFS box-side p50 ~105ms (c1) / ~158ms (c8); EU
client-inclusive p50 ~287ms (c1) / ~381ms (c8) (network +73-100ms); external
smoke non-200 rate 0/20; prewarm gate requires >=90% cached prefix.

**All EIGHT monitors below ship with dp-router-v5.3** (none are follow-ups);
the four from the observability pass plus four from the prod-readiness audit
(`disk_low`, `backend_unresponsive`, `queue_saturation`, `rss_growth`).

| Monitor | Fires when | Warn / Crit | One-line runbook |
|---------|-----------|-------------|------------------|
| `prewarm_failure` | `gemma_router.prewarm_failures.count` >= 1 in 5m | crit 1 | Replica out of LB (503) or serving cold-prefix — check `router_prewarm_state`, warmup file, re-roll. |
| `non_200_rate` | non-200 / requests over 5m | warn 1% / crit 5% | Break down `router_errors_total` by kind/code; upstream => backend errors, proxy => backend unreachable (`router_backend_up`). Mid-stream truncations show as `router_stream_aborts_total`. |
| `cache_hit_decline` | server-side `vllm:prefix_cache_hits_total / vllm:prefix_cache_queries_total` (as `gemma_router.vllm_prefix_cache_{hits,queries}.count`) 10m ratio low | warn <80% / crit <60% | Prefix recompute — check prewarm, affinity churn (miss/rebind counters), KV eviction. **Server-side by design:** Together strips `usage.cached_tokens` (always None), so the client `gemma.voice.cache_hit_pct` gauge is blind in prod; the engine counters on the aggregated `/metrics` are authoritative. |
| `ttfs_p95` | `p95:gemma.voice.ttfs_ms` 10m | warn 600ms / crit 900ms | Split TTFT vs TTFS; correlate cache-hit, prewarm_ready, saturation; re-roll a hot replica. |
| `disk_low` | free/total ephemeral disk < 10% (10m) | crit 10% | Find the writer (`du` logs/core/tmp); `ulimit -c 0` is baked so cores shouldn't exist; re-roll if the layer filled. |
| `backend_unresponsive` | `gemma_router.backend_up` < 1 over **2m** | crit | Hung engine = up-but-unscrapable — the ONLY catch for the SIGSTOP-class wedge (inflight climbs, errs stay 0). Kill/re-roll the replica. Window deliberately 2m, not 5m: realtime endpoint. |
| `queue_saturation` | `vllm:num_requests_waiting` > 12 per backend (5m) | crit 12 | Sustained queue = over max_num_seqs headroom; add replicas (scale-out is THE lever; single-GPU tuning is closed). |
| `rss_growth` | container RSS +512MiB/+1GiB over 30m (change alert) | warn 512MiB / crit 1GiB | Leak signature vs warm plateau; correlate tracked_sessions (LRU-capped) + inflight; NOTE HBM KV-block leaks are invisible here — use the KV return-to-idle check. |

### Importing

```bash
# API import (per file):
for f in alerts/*.monitor.json; do
  curl -X POST "https://api.datadoghq.com/api/v1/monitor" \
    -H "DD-API-KEY: $DD_API_KEY" -H "DD-APPLICATION-KEY: $DD_APP_KEY" \
    -H "Content-Type: application/json" -d @"$f"
done
```

Terraform (`datadog_monitor`): load each file with `jsondecode(file(...))` and
map fields (`name`, `type`, `query`, `message`, `tags`, `priority`,
`options.thresholds` -> `monitor_thresholds`). The JSON is intentionally the
Datadog API shape so it round-trips through `terraform import datadog_monitor.x <id>`.

> Notifier handles (`@slack-gemma-serving`, `@pagerduty-voice`) are placeholders —
> point them at the real Gemma serving Slack channel / PagerDuty service before import.

### Post-import validation (required)

A local `router_backend_up=0` (or any metric visible on `/metrics`) does **NOT**
validate Datadog ingestion or monitor evaluation. After the scrape config +
monitor import, fire a synthetic end-to-end test: temporarily lower a threshold
(or use Datadog's monitor "test notifications"), confirm the alert transitions
and the Slack/PagerDuty notification arrives, then restore. Do this once per
environment before trusting the alert set.

### Leak-claims wording (honest scope)

The 2026-07-12 audit soak was a **bounded** 12-minute churn: it showed router
state capped (100k LRU) and container RSS flat after fill. That is *"no leak
observed in the bounded router soak"* — NOT "leak-free". KV-allocator behavior
is verified separately by the **KV return-to-idle invariant** (record
`vllm:gpu_cache_usage_perc`/block usage at idle, run churn, drain to zero
in-flight, verify usage returns to the idle baseline — leaked KV blocks inside
preallocated HBM are invisible to RSS/nvidia-smi). Long-duration disk behavior
is covered only by the `disk_low` monitor, not by soak evidence.
