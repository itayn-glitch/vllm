#!/usr/bin/env python3
"""Session-sticky DP router for N vLLM workers inside one Together container.

Listens on :8000 (Together's port); workers on 127.0.0.1:8100..810(N-1).

Routing:
  * x-session-id / x-conversation-id header -> consistent hash to a backend,
    stable across requests. Guard: if the hashed backend's inflight exceeds
    (2 * min-backend inflight + 4) when the session is FIRST seen, route the
    session to the least-inflight backend instead and remember the override
    (in-memory only) so the session stays sticky to the override.
  * no session header -> least-inflight, tiebreak round-robin.
  * non-generate paths (/v1/models, /version, ...) -> backend 0.

Suffix-miss-aware routing (VLLM_ROUTER_SUFFIX_AWARE=1, default ON):
  Every replica prewarms the shared system+tools prefix, so a session whose
  conversation SUFFIX does not extend what its sticky backend last saw
  ("reset"/"rewrite") has zero suffix locality -- moving it costs nothing.
  Per session we remember a rolling-hash fingerprint of the messages array we
  last forwarded. On each request:
    * sticky session whose new conversation EXTENDS the stored fingerprint
      -> keep sticky (unchanged fast path)                [sticky_hits]
    * sticky session that does NOT extend (reset/rewrite)
      -> route to least-inflight, re-stick + refresh fp   [suffix_miss_moves]
    * brand-new session
      -> route to least-inflight, stick + store fp        [new_sessions]
  Set VLLM_ROUTER_SUFFIX_AWARE=0 to fall back to byte-identical consistent-hash
  behavior. Malformed / unparseable bodies fall back to sticky.

Prewarm-gated readiness (P1 fix, 2026-07-11):
  A fresh Together replica must NOT enter load balancing before its shared
  prefix is cached on every backend, otherwise scale-up serves multi-second
  cold-prefix requests. /health therefore returns 503 until BOTH:
    (a) every backend /health is 200, AND
    (b) the prewarm gate reports ready.

  PREWARM_REQUIRED semantics (P0 review fix, 2026-07-11):
    * WARMUP_PROMPT_FILE unset -> PREWARM_REQUIRED defaults to 0: prewarm is
      skipped and readiness follows backend health alone (dev / explicitly-no-
      prewarm mode; logged). If PREWARM_REQUIRED is EXPLICITLY truthy while
      WARMUP_PROMPT_FILE is unset/empty, that is a misconfiguration ->
      terminal FAILURE (503), never a silent skip. The production image bakes
      PREWARM_REQUIRED=1 + WARMUP_PROMPT_FILE=/models/warmup-prompt.txt so
      required mode cannot be disabled by forgetting env vars.
    * WARMUP_PROMPT_FILE set   -> PREWARM_REQUIRED defaults to 1: a missing
      warmup file, a prewarm failure, or exceeding PREWARM_TIMEOUT_S (default
      180s, timed from when all backends are healthy) keeps /health at 503 so
      the deploy FAILS VISIBLY instead of silently serving cold-prefix traffic.
    * PREWARM_ALLOW_DEGRADED=1 -> explicit override: failure/timeout/missing
      file grants readiness anyway, with a loud log (escape hatch when serving
      degraded beats not serving).
    Both can be forced explicitly (PREWARM_REQUIRED=0/1).
  Prewarm state (incl. required / allow_degraded) is exposed in /router/stats.

/health          -> 200 only when ALL backends /health are 200 AND the prewarm
                    gate is ready (done/skipped; failed/timeout only when not
                    required or PREWARM_ALLOW_DEGRADED=1); else 503.
/router/stats    -> per-backend inflight + assigned-session counts + overrides
                    + suffix-aware decision counters + prewarm state + errors.
/metrics         -> aggregated Prometheus: every backend's /metrics relabeled
                    with backend="<idx>" (NOT summed -- pure relabel, histogram
                    buckets stay per-backend) PLUS router-native counters
                    (requests, errors by kind/status, inflight, stickiness
                    hits/misses/rebinds, prewarm state + failures). Replaces the
                    old single-backend passthrough (x-router-backend: 0).

SSE responses are streamed through chunk-by-chunk, no buffering (voice TTFS).
Every proxied response carries `x-router-backend: <idx>` for debuggability.
"""
import asyncio
import hashlib
import json
import logging
import os
import shutil
import time
from collections import OrderedDict

from aiohttp import ClientSession, ClientTimeout, TCPConnector, web

log = logging.getLogger("router")
_START_TIME = time.time()
logging.basicConfig(level=logging.INFO, format="[router] %(asctime)s %(levelname)s %(message)s")

GPU_COUNT = int(os.getenv("GPU_COUNT", "1"))
LISTEN_PORT = int(os.getenv("PORT", "8000"))
BACKEND_BASE_PORT = int(os.getenv("BACKEND_BASE_PORT", "8100"))
BACKENDS = [f"http://127.0.0.1:{BACKEND_BASE_PORT + i}" for i in range(GPU_COUNT)]
SESSION_HEADERS = ("x-session-id", "x-conversation-id")
GENERATE_PATHS = ("/v1/completions", "/v1/chat/completions", "/v1/embeddings", "/v1/audio")
CHAT_PATHS = ("/v1/chat/completions",)   # paths whose body carries a `messages` array
MAX_SESSIONS = 100_000          # in-memory map cap (evict oldest)
OVERRIDE_SLACK = 4              # override if inflight[h] > 2*min_inflight + OVERRIDE_SLACK
SUFFIX_AWARE = os.getenv("VLLM_ROUTER_SUFFIX_AWARE", "1").strip() not in ("0", "false", "no", "")
WARMUP_PROMPT_FILE = os.getenv("WARMUP_PROMPT_FILE", "").strip()   # optional shared-prefix prewarm
PREWARM_TIMEOUT_S = float(os.getenv("PREWARM_TIMEOUT_S", "180"))   # cap on warmup requests (post-health)
_TRUTHY = ("1", "true", "yes", "on")
# P0 review fix: when a warmup file is configured, prewarm is REQUIRED by default —
# failure/timeout keeps /health at 503 (deploy fails visibly) instead of serving cold.
PREWARM_REQUIRED = os.getenv(
    "PREWARM_REQUIRED", "1" if WARMUP_PROMPT_FILE else "0").strip().lower() in _TRUTHY
# Explicit escape hatch: allow degraded readiness on prewarm failure/timeout.
PREWARM_ALLOW_DEGRADED = os.getenv(
    "PREWARM_ALLOW_DEGRADED", "0").strip().lower() in _TRUTHY
# P0 review fix: second warmup request must show cached_tokens covering at least
# this fraction of prompt_tokens (else /metrics hit-delta fallback, else FAIL).
PREWARM_MIN_CACHED_FRACTION = float(os.getenv("PREWARM_MIN_CACHED_FRACTION", "0.9"))
# How long to wait for every backend to finish loading before prewarm gives up
# (engine load + CUDA-graph capture is minutes; keep generous).
WORKER_LOAD_TIMEOUT_S = float(os.getenv("WORKER_LOAD_TIMEOUT_S", "1800"))
# Model rename (next build, Itzik request 2026-07-13): the image serves BOTH
# wonderful/gemma-4-31b-it (new primary) and wonderful/gemma-ttfs (back-compat
# alias) — vLLM's --served-model-name takes multiple names and registers each
# in /v1/models, so requests naming either are accepted. SERVED_MODEL_NAME may
# be a space-separated list; the FIRST name is the primary (used here only as
# the /v1/models fallback for prewarm requests). The router itself never
# validates the request `model` field — bodies pass through byte-identically
# and the engine adjudicates, so both names work through the router by
# construction (tested in test_local_router.py).
_DEFAULT_SERVED_NAMES = ["wonderful/gemma-4-31b-it", "wonderful/gemma-ttfs"]


def _parse_served_model_names(raw) -> list:
    """Space-separated SERVED_MODEL_NAME -> list of names (default: both)."""
    names = (raw or "").split()
    return names or list(_DEFAULT_SERVED_NAMES)


SERVED_MODEL_NAMES = _parse_served_model_names(os.getenv("SERVED_MODEL_NAME"))
SERVED_MODEL_NAME = SERVED_MODEL_NAMES[0]
# Spike/hang survival: a backend that stalls (stops sending bytes) for longer
# than this aborts the proxied request -> frees the inflight slot + records a
# proxy error, instead of wedging forever (the client timeout was total=None,
# sock_read=None). Generous vs normal inter-token gaps; catches a SIGSTOP'd /
# CUDA-hung / deadlocked engine that still holds the TCP connection open.
PROXY_SOCK_READ_TIMEOUT_S = float(os.getenv("PROXY_SOCK_READ_TIMEOUT_S", "120"))
# Path whose free space is exported as router_disk_free_bytes (ephemeral disk).
ROUTER_DISK_PATH = os.getenv("ROUTER_DISK_PATH", "/")
# Bearer token protecting the operational endpoints (/metrics, /router/stats).
# Unset = open (dev/bench) with a loud boot warning; set in production.
METRICS_TOKEN = os.getenv("METRICS_TOKEN", "").strip()
HOP_HEADERS = {"connection", "keep-alive", "transfer-encoding", "te", "upgrade",
               "proxy-authenticate", "proxy-authorization", "content-length", "host"}

inflight = [0] * GPU_COUNT
total_reqs = [0] * GPU_COUNT
sessions: "OrderedDict[str, int]" = OrderedDict()   # session -> backend idx (incl. overrides)
# session -> (n_messages, cumulative_chain_hash) of the conversation last forwarded.
fingerprints: "OrderedDict[str, tuple]" = OrderedDict()
override_count = 0
# suffix-aware decision counters (exposed in /router/stats)
sticky_hits = 0
suffix_miss_moves = 0
new_sessions = 0
_rr = 0
# observability counters (exposed on /metrics + /router/stats)
error_counts: "dict[tuple, int]" = {}   # (kind, code) -> count; kind in {upstream, proxy}
prewarm_failures = 0                     # terminal prewarm failed/timeout transitions
# Mid-stream aborts (headers already sent, upstream failed mid-body): the client
# connection is HARD-CLOSED without the terminating chunk so SDKs surface an
# ERROR, never a truncated-but-"successful" 200. reason -> count.
stream_abort_counts: "dict[str, int]" = {}

# Prometheus text exposition content type (version 0.0.4).
PROM_CONTENT_TYPE = "text/plain; version=0.0.4; charset=utf-8"
# histogram/summary/counter sample suffixes whose family is the stripped base
# (used only to attach samples to the right HELP/TYPE family when aggregating).
_FAMILY_SUFFIXES = ("_bucket", "_sum", "_count", "_created", "_total", "_gcount", "_gsum")


def _bump_error(kind: str, code) -> None:
    k = (kind, str(code))
    error_counts[k] = error_counts.get(k, 0) + 1


def _bump_stream_abort(reason: str) -> None:
    stream_abort_counts[reason] = stream_abort_counts.get(reason, 0) + 1


class PrewarmGate:
    """State machine for prewarm-gated readiness.

    States:
      pending          -> initial; task not started / waiting for backends
      running          -> backends healthy, firing warmup requests
      done             -> warmup succeeded on every backend (ideal path)
      skipped          -> WARMUP_PROMPT_FILE unset (no prewarm configured)
      failed           -> missing warmup file / warmup errored / backends
                          never healthy
      timeout          -> warmup exceeded PREWARM_TIMEOUT_S

    Readiness (P0 review fix):
      done / skipped   -> always ready.
      failed / timeout -> ready ONLY when prewarm is not required
                          (PREWARM_REQUIRED=0) or explicitly degraded
                          (PREWARM_ALLOW_DEGRADED=1); otherwise /health stays
                          503 and the deploy fails visibly.
      pending / running-> never ready.
    """

    TERMINAL = frozenset({"done", "skipped", "failed", "timeout"})
    DEGRADED = frozenset({"failed", "timeout"})

    def __init__(self, required=None, allow_degraded=None):
        self.state = "pending"
        self.detail = ""
        self.started_at = None    # when warmup requests began (backends healthy)
        self.finished_at = None
        self.required = PREWARM_REQUIRED if required is None else required
        self.allow_degraded = (PREWARM_ALLOW_DEGRADED if allow_degraded is None
                               else allow_degraded)

    def mark_running(self):
        self.state = "running"
        self.started_at = time.time()

    def _terminal(self, state, detail=""):
        self.state = state
        self.detail = detail
        self.finished_at = time.time()

    def mark_done(self):
        self._terminal("done")

    def mark_skipped(self, detail):
        self._terminal("skipped", detail)

    def mark_failed(self, detail):
        global prewarm_failures
        prewarm_failures += 1
        self._terminal("failed", detail)

    def mark_timeout(self, detail=""):
        global prewarm_failures
        prewarm_failures += 1
        self._terminal("timeout", detail or f"exceeded PREWARM_TIMEOUT_S={PREWARM_TIMEOUT_S}s")

    @property
    def ready(self) -> bool:
        if self.state in ("done", "skipped"):
            return True
        if self.state in self.DEGRADED:
            return (not self.required) or self.allow_degraded
        return False

    @property
    def elapsed(self):
        if self.started_at is None:
            return None
        end = self.finished_at if self.finished_at is not None else time.time()
        return round(end - self.started_at, 3)

    def snapshot(self) -> dict:
        return {
            "state": self.state,
            "ready": self.ready,
            "required": self.required,
            "allow_degraded": self.allow_degraded,
            "detail": self.detail,
            "warmup_file": WARMUP_PROMPT_FILE or None,
            "timeout_s": PREWARM_TIMEOUT_S,
            "elapsed_s": self.elapsed,
        }

    def log_outcome(self, reason: str) -> None:
        """Loud, uniform log for every non-done terminal transition."""
        if self.ready:
            log.error("prewarm %s: %s -> READY %s (required=%s allow_degraded=%s) — "
                      "fresh replica may serve cold-prefix requests",
                      self.state.upper(), reason,
                      "DEGRADED" if self.state in self.DEGRADED else "(not required)",
                      self.required, self.allow_degraded)
        else:
            log.error("prewarm %s: %s -> /health HELD AT 503 (PREWARM_REQUIRED=1). "
                      "Deploy fails visibly; set PREWARM_ALLOW_DEGRADED=1 to serve "
                      "degraded instead.", self.state.upper(), reason)


prewarm = PrewarmGate()


def _least_inflight() -> int:
    global _rr
    m = min(inflight)
    candidates = [i for i, v in enumerate(inflight) if v == m]
    _rr += 1
    return candidates[_rr % len(candidates)]


def _session_id(request: web.Request):
    for h in SESSION_HEADERS:
        if h in request.headers:
            return request.headers[h]
    return None


def _chain_hashes(messages) -> list:
    """Cumulative rolling md5 chain over the messages array.

    Returns a list ``cum`` where ``cum[i]`` depends on ``messages[0..i]``. Two
    conversations share a prefix of length k iff their ``cum[k-1]`` match, so a
    new conversation EXTENDS a stored one of length L iff ``cum[L-1]`` equals
    the stored fingerprint.
    """
    cum = []
    h = hashlib.md5()
    for m in messages:
        try:
            blob = json.dumps(m, sort_keys=True, separators=(",", ":"))
        except (TypeError, ValueError):
            blob = repr(m)
        h.update(blob.encode("utf-8", "replace"))
        cum.append(h.hexdigest())
    return cum


def _fingerprint(body: bytes, path: str):
    """(n_messages, cumulative_hashes) for a chat body, or None if not parseable.

    None => caller should fall back to sticky (malformed / non-chat body).
    """
    if not any(path.startswith(p) for p in CHAT_PATHS):
        return None
    try:
        data = json.loads(body)
        messages = data.get("messages")
        if not isinstance(messages, list) or not messages:
            return None
        return len(messages), _chain_hashes(messages)
    except (ValueError, AttributeError, TypeError):
        return None


def _remember(sess: str, target: int, fp) -> None:
    sessions[sess] = target
    sessions.move_to_end(sess)
    if len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    if fp is not None:
        n, cum = fp
        fingerprints[sess] = (n, cum[-1])
        fingerprints.move_to_end(sess)
        if len(fingerprints) > MAX_SESSIONS:
            fingerprints.popitem(last=False)


def _pick_backend_sticky(sess: str) -> int:
    """Original consistent-hash + overload-override policy (SUFFIX_AWARE off)."""
    global override_count
    if sess in sessions:
        sessions.move_to_end(sess)
        return sessions[sess]
    hashed = int.from_bytes(hashlib.md5(sess.encode()).digest()[:8], "big") % GPU_COUNT
    target = hashed
    if inflight[hashed] > 2 * min(inflight) + OVERRIDE_SLACK:
        target = _least_inflight()
        if target != hashed:
            override_count += 1
            log.info("session %s override: hashed=%d (inflight=%d) -> %d (inflight=%d)",
                     sess[:32], hashed, inflight[hashed], target, inflight[target])
    sessions[sess] = target
    if len(sessions) > MAX_SESSIONS:
        sessions.popitem(last=False)
    return target


def _pick_backend(request: web.Request, body: bytes) -> int:
    global sticky_hits, suffix_miss_moves, new_sessions
    sess = _session_id(request)
    if sess is None:
        return _least_inflight()

    if not SUFFIX_AWARE:
        return _pick_backend_sticky(sess)

    fp = _fingerprint(body, request.rel_url.path)   # (n, cum) or None
    if sess in sessions:
        prev = fingerprints.get(sess)
        extends = True   # default: fall back to sticky (malformed body or no stored fp)
        if fp is not None and prev is not None:
            prev_len, prev_fp = prev
            _, cum = fp
            extends = prev_len > 0 and len(cum) >= prev_len and cum[prev_len - 1] == prev_fp
        if extends:
            sticky_hits += 1
            _remember(sess, sessions[sess], fp)   # keep sticky, refresh fp
            return sessions[sess]
        # suffix miss: zero locality -> move to least-inflight, re-stick there.
        target = _least_inflight()
        suffix_miss_moves += 1
        log.info("session %s suffix-miss -> backend %d (inflight=%d)",
                 sess[:32], target, inflight[target])
        _remember(sess, target, fp)
        return target

    # brand-new session -> least-inflight
    target = _least_inflight()
    new_sessions += 1
    _remember(sess, target, fp)
    return target


async def proxy(request: web.Request) -> web.StreamResponse:
    path = request.rel_url.path_qs
    body = await request.read()
    if any(request.rel_url.path.startswith(p) for p in GENERATE_PATHS):
        idx = _pick_backend(request, body)
    else:
        idx = 0
    url = BACKENDS[idx] + path
    fwd = {k: v for k, v in request.headers.items() if k.lower() not in HOP_HEADERS}
    client: ClientSession = request.app["client"]
    inflight[idx] += 1
    total_reqs[idx] += 1
    resp = None
    prepared = False
    try:
        async with client.request(request.method, url, data=body, headers=fwd) as up:
            if up.status >= 400:
                _bump_error("upstream", up.status)
            resp = web.StreamResponse(status=up.status)
            for k, v in up.headers.items():
                if k.lower() not in HOP_HEADERS:
                    resp.headers[k] = v
            resp.headers["x-router-backend"] = str(idx)
            await resp.prepare(request)          # chunked; no buffering
            prepared = True
            async for chunk in up.content.iter_any():
                await resp.write(chunk)           # flushes per chunk (SSE-safe)
            await resp.write_eof()
            return resp
    except (asyncio.CancelledError, ConnectionResetError):
        raise
    except Exception as e:  # noqa: BLE001
        _bump_error("proxy", 502)
        log.error("proxy error to backend %d %s: %r", idx, url, e)
        if prepared:
            # Headers already flushed to the client (mid-stream backend stall /
            # sock_read timeout / RST): we cannot switch to a 502 body, and we
            # must NOT end the truncated stream cleanly — a clean EOF would make
            # SDKs treat a half response / truncated tool-call JSON as SUCCESS.
            # Hard-abort the client connection WITHOUT the terminating chunk
            # (chunked encoding => clients raise incomplete-read/peer-closed).
            reason = ("upstream_timeout"
                      if isinstance(e, (asyncio.TimeoutError, TimeoutError))
                      else "upstream_error")
            _bump_stream_abort(reason)
            log.error("aborting client connection mid-stream (reason=%s, backend %d)",
                      reason, idx)
            try:
                resp.force_close()
                if request.transport is not None:
                    request.transport.abort()
            except Exception:  # noqa: BLE001
                pass
            return resp
        return web.json_response({"error": f"router: backend {idx} failed: {e!r}"}, status=502)
    finally:
        inflight[idx] -= 1


async def _backend_healthy(client: ClientSession, b: str) -> bool:
    try:
        async with client.get(b + "/health", timeout=ClientTimeout(total=5)) as r:
            return r.status == 200
    except Exception:  # noqa: BLE001
        return False


async def health(request: web.Request) -> web.Response:
    client: ClientSession = request.app["client"]
    results = await asyncio.gather(*(_backend_healthy(client, b) for b in BACKENDS))
    if not all(results):
        bad = [i for i, ok in enumerate(results) if not ok]
        return web.json_response({"unhealthy_backends": bad}, status=503)
    if not prewarm.ready:
        # Backends up but shared prefix not yet cached -> stay out of the LB.
        return web.json_response(
            {"status": "warming", "prewarm": prewarm.snapshot()}, status=503)
    return web.Response(text="OK")


def _sample_name(line: str) -> str:
    """Metric name of a Prometheus sample line (`name{...} v` or `name v`)."""
    lb = line.find("{")
    sp = line.find(" ")
    if lb != -1 and (sp == -1 or lb < sp):
        return line[:lb]
    return line[:sp] if sp != -1 else line


def _relabel_line(line: str, backend_idx: int) -> str:
    """Inject ``backend="<idx>"`` as the FIRST label of a Prometheus sample.

    Relabels only -- values are never merged or summed across backends, so
    histogram buckets stay per-backend and correct.
    """
    label = f'backend="{backend_idx}"'
    lb = line.find("{")
    sp = line.find(" ")
    if lb != -1 and (sp == -1 or lb < sp):
        name = line[:lb]
        inner, _, value = line[lb + 1:].partition("}")
        inner = inner.strip()
        body = f"{label},{inner}" if inner else label
        return f"{name}{{{body}}}{value}"
    name, _, value = line.partition(" ")
    return f'{name}{{{label}}} {value}'


def _aggregate_backend_metrics(backend_texts) -> str:
    """Merge per-backend Prometheus texts, relabeling every sample by backend.

    Args:
        backend_texts: iterable of ``(backend_idx, text_or_None)``. A ``None``
            text (scrape failure) contributes no samples.

    Returns:
        Prometheus exposition text. HELP/TYPE lines are emitted once per family
        (identical across replicas); samples are grouped under their family and
        carry a ``backend`` label. Nothing is summed -- pure relabel.
    """
    help_lines: "OrderedDict[str, str]" = OrderedDict()
    type_lines: "OrderedDict[str, str]" = OrderedDict()
    samples: "OrderedDict[str, list]" = OrderedDict()

    def _touch(family: str) -> None:
        if family not in samples:
            samples[family] = []

    def _family_of(name: str) -> str:
        if name in type_lines or name in help_lines:
            return name
        for suf in _FAMILY_SUFFIXES:
            if name.endswith(suf):
                base = name[: -len(suf)]
                if base in type_lines or base in help_lines:
                    return base
        return name

    for idx, text in backend_texts:
        if not text:
            continue
        for raw in text.splitlines():
            line = raw.rstrip()
            if not line:
                continue
            if line.startswith("#"):
                parts = line.split(None, 3)
                if len(parts) >= 3 and parts[1] in ("HELP", "TYPE"):
                    fam = parts[2]
                    _touch(fam)
                    if parts[1] == "HELP":
                        help_lines.setdefault(fam, line)
                    else:
                        type_lines.setdefault(fam, line)
                continue
            fam = _family_of(_sample_name(line))
            _touch(fam)
            samples[fam].append(_relabel_line(line, idx))

    out = []
    for fam in samples:
        if fam in help_lines:
            out.append(help_lines[fam])
        if fam in type_lines:
            out.append(type_lines[fam])
        out.extend(samples[fam])
    return "\n".join(out)


def _disk_usage(path: str = None):
    """(free_bytes, total_bytes) for the writable/ephemeral path, or (None, None)."""
    try:
        u = shutil.disk_usage(path or ROUTER_DISK_PATH)
        return u.free, u.total
    except Exception:  # noqa: BLE001
        return None, None


def _container_rss_bytes():
    """Summed VmRSS of every process in the container (router + all engines).

    The router shares the container PID namespace with the vLLM workers, so
    walking /proc/<pid>/status VmRSS yields whole-container RSS -- the single
    gauge that reveals a sustained memory leak (router session map growth OR
    engine RSS creep) so it can be alerted on. Returns None off Linux / when
    /proc is unavailable (gauge is then simply not emitted).
    """
    total = 0
    found = False
    try:
        pids = os.listdir("/proc")
    except OSError:
        return None
    for pid in pids:
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        total += int(line.split()[1]) * 1024   # kB -> bytes
                        found = True
                        break
        except (OSError, ValueError):
            continue
    return total if found else None


def _render_router_metrics() -> str:
    """Router-native Prometheus counters/gauges (no backend scrape needed)."""
    L = []
    L.append("# HELP router_up Router process is serving (always 1).")
    L.append("# TYPE router_up gauge")
    L.append("router_up 1")
    L.append("# HELP router_gpu_count Number of DP backends behind the router.")
    L.append("# TYPE router_gpu_count gauge")
    L.append(f"router_gpu_count {GPU_COUNT}")

    L.append("# HELP router_requests_total Requests proxied to each backend.")
    L.append("# TYPE router_requests_total counter")
    for i, v in enumerate(total_reqs):
        L.append(f'router_requests_total{{backend="{i}"}} {v}')

    L.append("# HELP router_inflight In-flight proxied requests per backend.")
    L.append("# TYPE router_inflight gauge")
    for i, v in enumerate(inflight):
        L.append(f'router_inflight{{backend="{i}"}} {v}')

    L.append("# HELP router_errors_total Proxy/upstream errors by kind and status code.")
    L.append("# TYPE router_errors_total counter")
    if error_counts:
        for (kind, code), v in sorted(error_counts.items()):
            L.append(f'router_errors_total{{kind="{kind}",code="{code}"}} {v}')
    else:
        L.append('router_errors_total{kind="none",code="0"} 0')

    L.append("# HELP router_stream_aborts_total Mid-stream client aborts "
             "(headers sent, upstream failed; connection hard-closed) by reason.")
    L.append("# TYPE router_stream_aborts_total counter")
    if stream_abort_counts:
        for reason, v in sorted(stream_abort_counts.items()):
            L.append(f'router_stream_aborts_total{{reason="{reason}"}} {v}')
    else:
        L.append('router_stream_aborts_total{reason="none"} 0')

    L.append("# HELP router_sticky_hits_total Sticky sessions kept on backend (suffix extends).")
    L.append("# TYPE router_sticky_hits_total counter")
    L.append(f"router_sticky_hits_total {sticky_hits}")
    L.append("# HELP router_suffix_miss_moves_total Sticky sessions moved on a suffix/affinity miss.")
    L.append("# TYPE router_suffix_miss_moves_total counter")
    L.append(f"router_suffix_miss_moves_total {suffix_miss_moves}")
    L.append("# HELP router_new_sessions_total Brand-new sessions bound to a backend.")
    L.append("# TYPE router_new_sessions_total counter")
    L.append(f"router_new_sessions_total {new_sessions}")
    L.append("# HELP router_overrides_total Sessions rebound off their hashed backend by the overload guard.")
    L.append("# TYPE router_overrides_total counter")
    L.append(f"router_overrides_total {override_count}")
    L.append("# HELP router_tracked_sessions Sessions currently in the affinity map.")
    L.append("# TYPE router_tracked_sessions gauge")
    L.append(f"router_tracked_sessions {len(sessions)}")

    snap = prewarm.snapshot()
    L.append("# HELP router_prewarm_ready Prewarm gate grants readiness (1) or holds /health at 503 (0).")
    L.append("# TYPE router_prewarm_ready gauge")
    L.append(f"router_prewarm_ready {1 if snap['ready'] else 0}")
    L.append("# HELP router_prewarm_state Current prewarm state (1 for the active state).")
    L.append("# TYPE router_prewarm_state gauge")
    for st in ("pending", "running", "done", "skipped", "failed", "timeout"):
        L.append(f'router_prewarm_state{{state="{st}"}} {1 if snap["state"] == st else 0}')
    L.append("# HELP router_prewarm_failures_total Terminal prewarm failed/timeout transitions since start.")
    L.append("# TYPE router_prewarm_failures_total counter")
    L.append(f"router_prewarm_failures_total {prewarm_failures}")

    # --- prod-readiness leak/saturation gauges (audit/prod-readiness) ---
    L.append("# HELP router_uptime_seconds Seconds since the router process started.")
    L.append("# TYPE router_uptime_seconds gauge")
    L.append(f"router_uptime_seconds {round(time.time() - _START_TIME, 1)}")

    free, total = _disk_usage()
    if free is not None:
        L.append("# HELP router_disk_free_bytes Free bytes on the router's writable/ephemeral path.")
        L.append("# TYPE router_disk_free_bytes gauge")
        L.append(f"router_disk_free_bytes {free}")
        L.append("# HELP router_disk_total_bytes Total bytes on the router's writable/ephemeral path.")
        L.append("# TYPE router_disk_total_bytes gauge")
        L.append(f"router_disk_total_bytes {total}")

    rss = _container_rss_bytes()
    if rss is not None:
        L.append("# HELP router_container_rss_bytes Summed VmRSS of all processes in the container (router + engines).")
        L.append("# TYPE router_container_rss_bytes gauge")
        L.append(f"router_container_rss_bytes {rss}")
    return "\n".join(L)


async def _scrape_metrics(client: ClientSession, b: str):
    """Fetch one backend's /metrics text, or None on any failure/non-200.

    Timeout is deliberately SHORT (3s): a hung (SIGSTOP/CUDA-wedged) backend
    must cost at most 3s so the aggregated /metrics response still lands
    inside the external scraper's window (Datadog default 10s; keep its
    timeout > 5s) and the healthy backends' samples + backend_up=0 for the
    hung one are not lost with the whole scrape.
    """
    try:
        async with client.get(b + "/metrics", timeout=ClientTimeout(total=3)) as r:
            if r.status != 200:
                return None
            return await r.text()
    except Exception:  # noqa: BLE001
        return None


async def metrics(request: web.Request) -> web.Response:
    """Aggregated Prometheus endpoint: router-native + all backends relabeled."""
    client: ClientSession = request.app["client"]
    texts = await asyncio.gather(*(_scrape_metrics(client, b) for b in BACKENDS))
    up = ["# HELP router_backend_up Backend /metrics scrape succeeded (1) or failed (0).",
          "# TYPE router_backend_up gauge"]
    for i, t in enumerate(texts):
        up.append(f'router_backend_up{{backend="{i}"}} {1 if t else 0}')
    agg = _aggregate_backend_metrics(list(enumerate(texts)))
    body = "\n".join([_render_router_metrics(), "\n".join(up), agg]).rstrip() + "\n"
    return web.Response(body=body.encode("utf-8"),
                        headers={"Content-Type": PROM_CONTENT_TYPE})


async def stats(request: web.Request) -> web.Response:
    per_backend_sessions = [0] * GPU_COUNT
    for tgt in sessions.values():
        per_backend_sessions[tgt] += 1
    return web.json_response({
        "backends": BACKENDS,
        "inflight": inflight,
        "total_requests": total_reqs,
        "assigned_sessions": per_backend_sessions,
        "tracked_sessions": len(sessions),
        "overrides": override_count,
        "suffix_aware": SUFFIX_AWARE,
        "sticky_hits": sticky_hits,
        "suffix_miss_moves": suffix_miss_moves,
        "new_sessions": new_sessions,
        "errors": {f"{k[0]}:{k[1]}": v for k, v in error_counts.items()},
        "prewarm": prewarm.snapshot(),
        "prewarm_failures": prewarm_failures,
        "uptime_s": round(time.time() - _START_TIME, 1),
        "disk_free_bytes": _disk_usage()[0],
        "container_rss_bytes": _container_rss_bytes(),
        "time": time.time(),
    })


async def _model_id(client: ClientSession, b: str) -> str:
    try:
        async with client.get(b + "/v1/models", timeout=ClientTimeout(total=10)) as r:
            d = await r.json()
            return d["data"][0]["id"]
    except Exception:  # noqa: BLE001
        return SERVED_MODEL_NAME


async def _prefix_cache_stats(client: ClientSession, b: str):
    """(hits, queries) from the backend Prometheus /metrics, or (None, None)."""
    try:
        async with client.get(b + "/metrics", timeout=ClientTimeout(total=10)) as r:
            text = await r.text()
        hits = queries = None
        for line in text.splitlines():
            if line.startswith("vllm:prefix_cache_hits_total"):
                hits = float(line.rsplit(" ", 1)[1])
            elif line.startswith("vllm:prefix_cache_queries_total"):
                queries = float(line.rsplit(" ", 1)[1])
        return hits, queries
    except Exception:  # noqa: BLE001
        return None, None


async def _wait_healthy(client: ClientSession, idx: int, b: str) -> bool:
    """Poll a backend /health until 200 or WORKER_LOAD_TIMEOUT_S elapses."""
    deadline = time.time() + WORKER_LOAD_TIMEOUT_S
    while time.time() < deadline:
        if await _backend_healthy(client, b):
            return True
        await asyncio.sleep(2)
    log.error("prewarm: backend %d (%s) not healthy within %.0fs", idx, b, WORKER_LOAD_TIMEOUT_S)
    return False


async def _warm_one(client: ClientSession, idx: int, b: str, prompt: str) -> None:
    """Fire the shared-prefix prompt TWICE at one (already healthy) backend.

    First request populates the prefix cache, the second confirms the hit.

    P0 review fix (2026-07-11): a warmup that did not actually warm the prefix
    must FAIL prewarm, not silently mark it done. This raises RuntimeError
    (caught by _prewarm -> mark_failed) unless ALL of:
      (a) both requests return HTTP 200;
      (b) the second response carries evidence the prefix was hit:
          usage.prompt_tokens_details.cached_tokens >= 90% of prompt_tokens,
          OR (when usage lacks the field) the backend /metrics
          vllm:prefix_cache_hits_total increased across the two requests.
    """
    model = await _model_id(client, b)
    payload = {"model": model, "prompt": prompt, "max_tokens": 1,
               "temperature": 0.0, "stream": False}
    hits0, _ = await _prefix_cache_stats(client, b)
    statuses, last = [], None
    for _ in (1, 2):
        async with client.post(b + "/v1/completions", json=payload,
                               timeout=ClientTimeout(total=600)) as r:
            statuses.append(r.status)
            try:
                last = await r.json()
            except Exception:  # noqa: BLE001  (non-JSON error body)
                last = None
    if any(s != 200 for s in statuses):
        raise RuntimeError(
            f"backend {idx}: warmup HTTP status(es) {statuses} != 200 "
            f"(body: {str(last)[:300]})")

    usage = (last or {}).get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    cached = details.get("cached_tokens")
    prompt_tokens = usage.get("prompt_tokens")
    hits1, queries1 = await _prefix_cache_stats(client, b)

    if isinstance(cached, (int, float)) and isinstance(prompt_tokens, (int, float)) \
            and prompt_tokens > 0:
        frac = cached / prompt_tokens
        if frac < PREWARM_MIN_CACHED_FRACTION:
            raise RuntimeError(
                f"backend {idx}: second warmup request NOT served from prefix "
                f"cache: cached_tokens={cached}/{prompt_tokens} "
                f"({frac:.0%} < {PREWARM_MIN_CACHED_FRACTION:.0%})")
        log.info("prewarm backend %d done: model=%s prompt_tokens=%s cached_tokens=%s "
                 "(%.0f%% cached) prefix_cache_hits=%s prefix_cache_queries=%s",
                 idx, model, prompt_tokens, cached, 100 * frac, hits1, queries1)
        return

    # usage lacks cached_tokens -> fall back to /metrics prefix-cache hit delta.
    if hits0 is not None and hits1 is not None and hits1 > hits0:
        log.info("prewarm backend %d done (metrics fallback): model=%s "
                 "prompt_tokens=%s cached_tokens=%s prefix_cache_hits %s -> %s "
                 "(delta=%s) prefix_cache_queries=%s",
                 idx, model, prompt_tokens, cached, hits0, hits1,
                 hits1 - hits0, queries1)
        return
    raise RuntimeError(
        f"backend {idx}: no prefix-cache evidence after warmup: "
        f"usage cached_tokens={cached!r} prompt_tokens={prompt_tokens!r}, "
        f"/metrics prefix_cache_hits {hits0!r} -> {hits1!r} (no increase)")


async def _prewarm(app: web.Application) -> None:
    """Drive the prewarm gate to a terminal state; readiness follows the gate.

    Path (happy): wait for every backend healthy -> mark_running -> fire the
    shared-prefix warmup at all backends within PREWARM_TIMEOUT_S -> mark_done.
    Failure branches (missing file / failure / timeout) become terminal
    failed/timeout states: when PREWARM_REQUIRED, /health stays 503 (deploy
    fails visibly); when not required or PREWARM_ALLOW_DEGRADED=1, readiness
    is granted anyway with a loud log.
    """
    client: ClientSession = app["client"]

    if not WARMUP_PROMPT_FILE:
        if prewarm.required:
            # P1 review fix: PREWARM_REQUIRED explicitly truthy with no warmup
            # file is a misconfiguration -> terminal FAILURE (503), never a
            # silent skip that would let a cold replica into the LB.
            prewarm.mark_failed("PREWARM_REQUIRED set but WARMUP_PROMPT_FILE unset/empty")
            prewarm.log_outcome("PREWARM_REQUIRED truthy but WARMUP_PROMPT_FILE unset")
            return
        prewarm.mark_skipped("WARMUP_PROMPT_FILE unset")
        log.warning("prewarm: WARMUP_PROMPT_FILE unset -> skipped, ready on backend "
                    "health alone (fresh replicas may serve cold-prefix requests)")
        return
    if not os.path.exists(WARMUP_PROMPT_FILE):
        prewarm.mark_failed(f"file not found: {WARMUP_PROMPT_FILE}")
        prewarm.log_outcome(f"WARMUP_PROMPT_FILE {WARMUP_PROMPT_FILE} not found")
        return
    with open(WARMUP_PROMPT_FILE) as f:
        prompt = f.read()
    if not prompt.strip():
        # P0 review fix: an empty/whitespace-only warmup prompt warms nothing;
        # marking done on it would pass a cold replica into the LB.
        prewarm.mark_failed(f"warmup prompt file empty/whitespace-only: {WARMUP_PROMPT_FILE}")
        prewarm.log_outcome(f"warmup prompt file {WARMUP_PROMPT_FILE} is empty")
        return

    healthy = await asyncio.gather(*(_wait_healthy(client, i, b) for i, b in enumerate(BACKENDS)))
    if not all(healthy):
        bad = [i for i, ok in enumerate(healthy) if not ok]
        prewarm.mark_failed(f"backends never healthy: {bad}")
        prewarm.log_outcome(f"backends {bad} never became healthy")
        return

    prewarm.mark_running()
    log.info("prewarm: %d chars from %s -> %d backend(s), timeout %.0fs",
             len(prompt), WARMUP_PROMPT_FILE, GPU_COUNT, PREWARM_TIMEOUT_S)
    try:
        await asyncio.wait_for(
            asyncio.gather(*(_warm_one(client, i, b, prompt) for i, b in enumerate(BACKENDS))),
            timeout=PREWARM_TIMEOUT_S)
    except asyncio.TimeoutError:
        prewarm.mark_timeout()
        prewarm.log_outcome(f"exceeded PREWARM_TIMEOUT_S={PREWARM_TIMEOUT_S:.0f}s "
                            "(shared prefix may be only partially cached)")
        return
    except Exception as e:  # noqa: BLE001
        prewarm.mark_failed(repr(e))
        prewarm.log_outcome(f"warmup request failed: {e!r}")
        return
    prewarm.mark_done()
    log.info("prewarm: complete on all %d backend(s) in %.1fs -> READY",
             GPU_COUNT, prewarm.elapsed or 0.0)


async def _start_prewarm(app: web.Application) -> None:
    # Background task; /health is gated on `prewarm.ready` until it finishes.
    app["prewarm_task"] = asyncio.create_task(_prewarm(app))


def _authed(handler):
    """Token gate for operational/introspection routes.

    When METRICS_TOKEN is set, require `X-Metrics-Token: <token>` (primary —
    Together's public gateway consumes `Authorization: Bearer <together-key>`,
    so an external scraper cannot reuse that header) OR
    `Authorization: Bearer <token>` (fallback for direct/dev access);
    401 otherwise. /health (LB probes) and /v1/* (data plane, guarded by the
    platform's own auth) are deliberately NOT wrapped. When unset, behavior
    stays open (dev only — production startup fails closed, see make_app).
    """
    async def wrapped(request: web.Request):
        if METRICS_TOKEN:
            xtok = request.headers.get("X-Metrics-Token", "")
            auth = request.headers.get("Authorization", "")
            if xtok != METRICS_TOKEN and auth != f"Bearer {METRICS_TOKEN}":
                return web.json_response({"error": "unauthorized"}, status=401)
        return await handler(request)
    return wrapped


async def make_app() -> web.Application:
    app = web.Application(client_max_size=64 * 1024 * 1024)
    app["client"] = ClientSession(
        connector=TCPConnector(limit=0),
        timeout=ClientTimeout(total=None, sock_connect=10,
                              sock_read=PROXY_SOCK_READ_TIMEOUT_S),
        auto_decompress=False,
    )
    if not METRICS_TOKEN:
        if PREWARM_REQUIRED:
            # Fail CLOSED in production (PREWARM_REQUIRED=1 is the prod marker):
            # never ship an internet-facing replica with open ops endpoints.
            log.error(
                "METRICS_TOKEN unset while PREWARM_REQUIRED=1 (production mode) "
                "-> refusing to start with UNAUTHENTICATED /metrics + "
                "/router/stats. Set METRICS_TOKEN (secret env), or run dev "
                "mode with PREWARM_REQUIRED=0.")
            raise SystemExit(
                "METRICS_TOKEN required when PREWARM_REQUIRED=1")
        log.warning(
            "METRICS_TOKEN unset -> /metrics and /router/stats are "
            "UNAUTHENTICATED (dev mode). Set METRICS_TOKEN in production; "
            "requests then need 'X-Metrics-Token: <token>' (or "
            "'Authorization: Bearer <token>').")
    app.router.add_get("/health", health)
    app.router.add_get("/router/stats", _authed(stats))
    # Aggregated Prometheus endpoint: must precede the catch-all so /metrics is
    # served by the aggregator instead of being proxied to a single backend.
    app.router.add_get("/metrics", _authed(metrics))
    app.router.add_route("*", "/{tail:.*}", proxy)

    app.on_startup.append(_start_prewarm)

    async def close_client(a):
        await a["client"].close()
    app.on_cleanup.append(close_client)
    return app


if __name__ == "__main__":
    log.info("router starting: %d backend(s) %s -> :%d (suffix_aware=%s, prewarm_file=%s, "
             "prewarm_timeout=%.0fs, prewarm_required=%s, allow_degraded=%s)",
             GPU_COUNT, BACKENDS, LISTEN_PORT, SUFFIX_AWARE,
             WARMUP_PROMPT_FILE or "(none)", PREWARM_TIMEOUT_S,
             PREWARM_REQUIRED, PREWARM_ALLOW_DEGRADED)
    web.run_app(make_app(), host="0.0.0.0", port=LISTEN_PORT, access_log=None)
