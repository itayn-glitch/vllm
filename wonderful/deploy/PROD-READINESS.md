# Gemma-4 voice serving — production-readiness audit (dp-router-v5.2 lineage)

Scope: the Together Dedicated Container image (`serve-entrypoint.sh` + `local_router.py`
+ vLLM DP workers) for the Gemma-4 31B voice endpoint. Audit axes: spike survival,
memory/disk/KV leaks, crash/restart semantics, monitoring gaps.

Method: static read of the image sources on `feat/router-observability` (the obs
baseline) + on-box validation of the **actual live `dp-router-v52` image** on a private
DP2 instance (GPUs 2/3 of the H100 box, owner=prodaudit, NOT the live endpoint).
Code fixes on `audit/prod-readiness` (off the obs branch), each with a unit test.

Box run: container `prodaudit-dp2`, image `gemma4-m7-together:dp-router-v52`, GPU
device=2,3, router on host :28000, prewarm required + done (baked 12k-char / 2361-tok
warmup). Results JSONL at `s3://gemma-ttfs-code-staging-947073313802/results/prod-readiness/`.

---

## Verdicts (TL;DR)

- **Spike (c30→c60 on DP2, 48-tok warm requests + 20% abort-mid-stream): SAFE.**
  c30: 7886 req/62s, **0 errors**, TTFT p50/p95 **130/160 ms**, max 304 ms. c60: 9402
  req/62s, **0 errors**, TTFT p50/p95 **248/266 ms**, max 563 ms. Peak per-backend
  running 22 (of `max_num_seqs=24`), peak queue depth 5, prefix-cache hit **96.3%** under
  load. Abort-mid-stream (3457 aborts) freed slots cleanly — 0 errors. **Caveat:** this
  used the 2.3k prewarmed prefix + short outputs; it stresses the router/scheduler/abort
  path, NOT the 9.7k-token cold-prefill spike (that is prefill-bound and covered by the
  KV/prefill work, not this router audit). Safe concurrency ceiling for the router layer
  is well above c60/replica; the binding limit under real prompt sizes is prefill/KV, so
  scale by **replicas**, alert on queue depth (new `queue_saturation` monitor).
- **Leak — memory: no leak observed in the bounded (~12-min) router soak; router state capped.** ~12-min session-churn soak (brand-new session id every
  request, `tracked_sessions` driven to **98,504** ≈ the 100k cap): whole-container RSS grew
  **9.354 → 9.383 GiB (~5.2 MB/min) then went FLAT** (9.382/9.383/9.382/9.383) as the map
  approached the cap — a bounded fill, not a runaway. Prefix-cache hit-rate held **96.2%**;
  no error growth. kill-9 of one engine visibly freed ~7 GiB (9.38→2.44 GiB) → per-engine
  memory is reclaimed. (Longer >1h soak would confirm the plateau holds; mechanism is
  bounded by design — LRU cap proven in code + tests.)
- **Leak — disk: LOW risk, one real gap fixed** (no core-dump limit → fixed `ulimit -c 0`).
- **Leak — KV/cache: no creep**; prefix-cache hit-rate stable ~96% under churn, evictions working.
- **Crash/restart: correct but slow-fail**; fixed with entrypoint fail-fast + a hung-engine alert.
- **Top monitoring gaps closed:** disk-free, whole-container RSS, hung-engine, queue-depth
  gauges/alerts added. **One residual decision:** client-side `cache_hit_pct` is blind on
  Together (usage returns `cached_tokens=None`) — the `cache_hit_decline` alert must move
  to the server-side prefix-cache metric.

---

## Findings (severity-ordered)

Severity: **P1** = user-visible incident risk / silent failure; **P2** = degradation or
slow failure; **P3** = observability / hygiene.

| # | Sev | Axis | Finding | Fix | How we NOTICE in prod |
|---|-----|------|---------|-----|-----------------------|
| 1 | **P1** | Hang / spike | Upstream client had `timeout=ClientTimeout(total=None, sock_connect=10)` — **no read timeout**. A hung engine (CUDA-graph/kernel deadlock, or SIGSTOP) that holds the TCP connection open wedges every proxied request to it **forever**: `inflight[idx]` never decrements, no error is recorded, the SSE stream never ends. Confirmed on box (SIGSTOP test, §Hang). | Added `sock_read=PROXY_SOCK_READ_TIMEOUT_S` (120s) → stall aborts, 502s, frees the slot. `local_router.py:117,875` | `router_errors_total{kind=proxy}` rises (→ `non_200_rate` alert); `router_backend_up{backend}=0` when its /metrics also stalls (→ new **backend_unresponsive** alert). |
| 2 | **P1** | Monitoring | `cache_hit_decline` alert keys on client-side `gemma.voice.cache_hit_pct`, but **Together's API returns `usage.prompt_tokens_details=None`** (confirmed on box: prewarm had to fall back to the `/metrics` hit-delta because `cached_tokens=None`). So the client metric is **perpetually null** → the alert never evaluates (or fires no-data forever) = a **blind prefix-regression detector**, the single highest-value voice signal. | **Decision needed:** repoint `cache_hit_decline` to the server-side ratio `rate(vllm:prefix_cache_hits_total) / rate(vllm:prefix_cache_queries_total)` (both already exposed per-backend on the aggregated `/metrics`). Keep the client metric only for non-Together backends. | After repoint: server-side hit-rate (box-measured 96.3% under load) drives the alert; today it silently reports nothing. |
| 3 | **P2** | Crash/restart | Entrypoint launched workers with `&` then `exec python router`. Effects: (a) **no fail-fast** — if a worker dies, the router just 503s and (in `_prewarm`) can wait up to `WORKER_LOAD_TIMEOUT_S=1800s` before marking failed, i.e. up to ~30 min of 503 before the container gives up; (b) **no reaping** — the exec'd Python router does not reap the backgrounded workers (zombies); (c) SIGTERM from Together not forwarded to workers. | Supervise instead of `exec`: `wait -n` on all children → any exit tears the container down fast (Together restarts + re-prewarms); bash reaps zombies; `trap ... TERM` forwards shutdown. `serve-entrypoint.sh:96-131` | Container restart count (Together) instead of a long 503 flatline; `router_prewarm_failures_total` on the fresh replica; `backend_unresponsive` for the hung (not dead) case. |
| 4 | **P2** | Disk | No `ulimit -c 0`. A segfaulting engine can dump a **multi-GB core** into the container writable layer and fill the limited Together DCI ephemeral disk, which then breaks the prefix cache and logging. No disk-free signal existed to catch it. | `ulimit -c 0` in entrypoint (`serve-entrypoint.sh:11`) + new `router_disk_free_bytes`/`_total` gauges + **disk_low** alert. | New **disk_low** monitor (< 20% warn / < 10% crit); `router_disk_free_bytes` gauge. |
| 5 | **P2** | Spike / SSE | While a request is queued (scheduler waiting-queue) the router streams **nothing** until the backend emits its first byte — no keepalive/heartbeat. A deep, sustained queue (spike at real prompt sizes) leaves the SSE connection idle with 0 bytes; a client/LB idle-read timeout can drop it, and the abandoned stream still holds a scheduler slot until dequeued. On box the queue stayed shallow (peak 5) so it did not bite, but it is the spike failure mode at 9.7k prompts. | **Documented + alerted** (not code-changed — a router heartbeat risks corrupting the SSE token stream; better handled by capacity/replicas + client idle-timeout tuning). New **queue_saturation** alert on `vllm:num_requests_waiting`. | New **queue_saturation** monitor (>6 warn / >12 crit per backend); correlate with `gemma.voice.ttft_ms`. |
| 6 | **P3** | Monitoring | No memory-leak signal for the container. The router could not see engine RSS, and vLLM's own metrics don't give a clean whole-process RSS. "Will we notice creep?" = no. | Added `router_container_rss_bytes` = summed VmRSS of every PID in the container (router + both engines) via `/proc` — works because the router shares the container PID namespace. `local_router.py:541`. | New `router_container_rss_bytes` gauge → alert on sustained upward slope with flat throughput. |
| 7 | **P3** | Mem (router) | The sticky-session hypothesis ("**unbounded** map, grows forever") is **REFUTED**: both `sessions` and `fingerprints` are `OrderedDict` capped at `MAX_SESSIONS=100_000` with LRU eviction (`local_router.py:92,295-304`). Bounded worst-case ≈ 100k × (session-id + small tuple) ≈ tens of MB. **Real residual nuance:** eviction is by **count, not TTL** — on high churn the map pins ~100k stale sessions (box soak grew it fast, see §Soak) and `router_tracked_sessions` saturates at the cap rather than reflecting *active* sessions; the two dicts also evict independently. Not a leak; a gauge-interpretation caveat. | No code change required (bounded). Optionally add a TTL sweep if the 100k cap is ever memory-relevant. `router_tracked_sessions` already exposed. | `router_tracked_sessions` gauge (plateaus at 100k = churn signature, not a leak); `router_container_rss_bytes` proves boundedness. |
| 8 | **P3** | Spike | Whole request body is read into RAM before routing (`local_router.py:375`, needed for the suffix-fingerprint). Bounded by `client_max_size=64MB` × concurrency; voice bodies are small. Not an issue at observed sizes; noted for completeness. | None. | `router_container_rss_bytes`. |
| 9 | **P3** | Crash/restart | Router `/health` requires **ALL** backends healthy (`local_router.py:432`), so one dead/hung engine on a DP2 replica pulls the **whole replica** (both GPUs) out of the Together LB — 50% capacity loss per incident, and a transient 5s health-timeout under heavy load can flap the whole replica out. This is arguably correct (Together restarts), but there is no partial-capacity serving. | Documented (accepted tradeoff for a stateless replica). The fail-fast fix (§3) makes the down-time short + visible rather than a long 503. | Together replica-ready count; `router_backend_up` per backend shows which engine caused it. |

---

## Spike survival (axis 1) — box evidence

DP2, `max_num_seqs=24`/backend, `--max-num-batched-tokens 8192`, warm 2.3k prefix, 48-tok
outputs, 20% of requests aborted after first chunk.

| phase | conc | total | ok | aborted | errors | TTFT p50 | TTFT p95 | TTFT max | rps |
|-------|------|-------|-----|---------|--------|----------|----------|----------|-----|
| c30 | 30 | 7886 | 6309 | 1577 | **0** | 130.4 ms | 159.7 ms | 303.5 ms | 127.5 |
| c60 | 60 | 9402 | 7522 | 1880 | **0** | 247.9 ms | 265.6 ms | 563.2 ms | 151.9 |

Peak per-backend: running **22/24**, queue_waiting **5**, router inflight **32**. Prefix-cache
hit-rate under load **96.3%** (11.8M hits / 12.3M queries). **Degradation shape:** TTFT p50
roughly doubles c30→c60 (130→248 ms) while p95 stays tight (160→266 ms) — graceful, no cliff,
no timeouts, no OOM. Abort mid-stream (3457 total) frees slots cleanly (0 errors). The
router/scheduler/abort path is **not** the spike bottleneck; the binding constraint under real
9.7k prompts is prefill/KV (own workstream) → scale by replicas + alert on queue depth.

Client-disconnect handling: an aborted SSE (`r.close()` mid-stream) surfaces to the router as
`ConnectionResetError`/`CancelledError` on the next `resp.write()`, which is re-raised (not
swallowed) so aiohttp aborts the upstream and the `finally` decrements `inflight` — confirmed by
0-error aborts on box and by unit test `test_cancelled_error_propagates_and_frees_slot`.

## Soak (axis 2 + 4) — no leak observed in the bounded soak

Session-churn soak, ~12 min, concurrency 8, a **brand-new** `x-session-id` per request
(worst case for the router map). Container mem via host `docker stats` every ~20s
(the running v52 image predates the new `router_container_rss_bytes` gauge):

| t (s) | container RSS | tracked_sessions | prefix-cache hit |
|-------|---------------|------------------|------------------|
| 0     | 9.354 GiB | 4,382 | 96.3% |
| ~180  | 9.368 GiB | ~24,600 | 96.3% |
| ~360  | 9.383 GiB → **flat** | ~98,504 (≈100k cap) | 96.2% |

Slope in the fill phase ~5.2 MB/min, **decelerating to flat** as `tracked_sessions` hit the
`MAX_SESSIONS=100_000` LRU cap — i.e. the growth is the bounded session-map + prefix-cache
warmup, then it plateaus. No sustained upward creep, no error growth, KV/prefix-cache hit-rate
stable at ~96% (evictions working — axis 4 clean, no cache creep). Independent confirmation that
engine memory is reclaimed: **kill-9 of one backend dropped container mem 9.38 → 2.44 GiB**.
Verdict: **no leak observed in this bounded soak**; the sticky-map "unbounded" hypothesis is refuted (Finding #7). Scope caveat: KV-allocator health and long-duration disk behavior are NOT covered by this soak — the KV allocator is verified only by the return-to-idle invariant (idle KV/block usage -> churn -> drain -> back to the idle baseline; HBM block leaks are invisible to RSS/nvidia-smi), and disk by the disk_low monitor.

## Crash/restart — kill-9 (axis 5) — box evidence

kill-9 the backend-0 engine (in-container APIServer 285 + EngineCore 1752) under soak load:

```
[ 82.4s] before-kill    health=200 (3ms)  inflight=[4, 4]
[ 82.9s] SIGKILL backend0
[ 86.9s] killed         health=503 (7ms)  inflight=[1, 1]     <- detected in <7ms (conn-level)
[ ...  ] killed         health=503 (7-10ms) ...                <- stays 503, backend1 fine
[107.1s] backend0 still down; container NOT restarted
```

- Detection is **immediate** (~7 ms): a dead engine's socket refuses/500s fast, so router
  `/health` flips to 503 well within one Together health-poll interval → Together pulls the
  replica and (in prod) restarts the container, which re-runs prewarm.
- **Whole replica goes 503 on one dead engine** (Finding #9): `/health` requires all backends,
  so backend-1 (healthy) is also pulled — all-or-nothing per replica.
- **No in-container restart** (v52 `exec`s the router): the container sits at 503 until Together
  restarts it. The fail-fast entrypoint fix (Finding #3) turns this into a fast container exit so
  the restart+re-prewarm happens promptly instead of a long 503 flatline.

## Hung-engine detection — SIGSTOP (axis 5) — box evidence

SIGSTOP the backend-0 engine (a hung, not dead, engine — process alive, unresponsive):

```
[  0.0s] before         health=200 (4ms)   inflight=[4, 4]   errs=None
[  0.2s] SIGSTOP backend0
[  6.3s] direct backend0 /health -> 000 (6094ms)             <- backend health hangs
[ 16.2s] stopped        health=503 (5847ms) inflight=[8, 7]  errs=None
[ 36.1s] stopped        health=503 (5986ms) inflight=[9, 7]  errs=None
[ 66.2s] stopped        health=503 (5984ms) inflight=[13,12] errs=None   <- inflight WEDGES
[ 66.3s] SIGCONT backend0
[ 70.3s] resumed        health=200 (3ms)   inflight=[4, 4]   errs=None   <- clean recovery
```

Two important results:
1. **Detection works but is slow + the errors are invisible.** Router `/health` correctly returns
   503, but every probe now costs **~6 s** (the `_backend_healthy` 5 s timeout hits on the hung
   backend) — so the health endpoint itself degrades while an engine hangs, and Together could
   see health-poll timeouts. Crucially, `router_errors_total` stays **0** the whole time
   (`errs=None`): the wedged requests never return, so **no error-rate alert fires**. The new
   **backend_unresponsive** alert (`router_backend_up=0` while the router still serves) is the
   only signal that catches this class — validated here.
2. **The wedge (Finding #1) is real.** `inflight[0]` climbed 4→8→9→13 and never drained while
   the backend was stopped: on the v52 image the proxied requests to a hung backend hang
   **forever** (client had `sock_read=None`), silently pinning slots. The `sock_read=120s` fix
   makes each of those abort → 502 → free the slot → increment `router_errors_total{kind=proxy}`.
3. Recovery on SIGCONT is **clean and automatic** (~4 s back to 200, inflight drained).

---

## Monitoring gaps vs the obs branch — added (extends, does not duplicate)

New router-native gauges on `/metrics` + `/router/stats`: `router_disk_free_bytes`,
`router_disk_total_bytes`, `router_container_rss_bytes`, `router_uptime_seconds`.

New Datadog monitors under `observability/alerts/` (alongside the 4 existing):
- **disk_low** — `router_disk_free_bytes / _total` < 20%/10%.
- **backend_unresponsive** — `router_backend_up{backend}=0` sustained while the router still
  serves (= hung engine the process-liveness check misses).
- **queue_saturation** — `vllm:num_requests_waiting` > 6/12 per backend.

Still-open decision (Finding #2): repoint **cache_hit_decline** from the client metric
(null on Together) to the server-side `vllm:prefix_cache_hits_total / queries_total` ratio.

## What was fixed vs what needs a decision

**Fixed + tested (commit on `audit/prod-readiness`):** #1 read-timeout + mid-stream handling,
#3 entrypoint fail-fast/reap/trap, #4 `ulimit -c 0` + disk gauge/alert, #6 container-RSS gauge,
#5/queue + hung-engine + disk alerts. Unit tests +11 → **72 pass**.

**Needs a human decision:** #2 (repoint the cache-hit alert to server-side — one-line monitor
query change, but changes what "cache health" means and needs the Datadog OpenMetrics scrape
live); #5 (accept queue-depth-alert-only vs invest in an SSE heartbeat or per-request queue cap);
#9 (accept all-or-nothing replica health vs partial-capacity serving); #7 (add a session TTL
sweep only if the 100k cap ever shows in `router_container_rss_bytes`).
