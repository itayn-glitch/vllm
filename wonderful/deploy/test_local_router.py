#!/usr/bin/env python3
"""Pure-python unit tests for the Together DP session-sticky router.

No server, no GPUs: exercise the routing decision logic, the rolling-hash
conversation fingerprint (extend / reset / malformed), the LRU caps, and the
prewarm-gated readiness state machine incl. the timeout safety valve.

Run:  python -m unittest test_local_router -v
"""
import asyncio
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from collections import OrderedDict

# Import local_router.py sitting next to this test, with GPU_COUNT=2 so BACKENDS
# has two entries for the routing tests.
os.environ.setdefault("GPU_COUNT", "2")
_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "local_router", os.path.join(_HERE, "local_router.py"))
router = importlib.util.module_from_spec(_spec)
sys.modules["local_router"] = router
_spec.loader.exec_module(router)


class FakeURL:
    def __init__(self, path):
        self.path = path


class FakeReq:
    """Minimal stand-in for aiohttp.web.Request used by the routing helpers."""

    def __init__(self, headers=None, path="/v1/chat/completions"):
        self.headers = headers or {}
        self.rel_url = FakeURL(path)


def chat_body(msgs):
    return json.dumps({"messages": msgs}).encode()


def sess_req(sid, msgs=None, path="/v1/chat/completions"):
    return FakeReq(headers={"x-session-id": sid}, path=path)


class RouterTestBase(unittest.TestCase):
    def setUp(self):
        router.GPU_COUNT = 2
        router.BACKENDS = ["http://127.0.0.1:8100", "http://127.0.0.1:8101"]
        router.inflight = [0, 0]
        router.total_reqs = [0, 0]
        router.sessions = OrderedDict()
        router.fingerprints = OrderedDict()
        router.override_count = 0
        router.sticky_hits = 0
        router.suffix_miss_moves = 0
        router.new_sessions = 0
        router._rr = 0
        router.SUFFIX_AWARE = True
        router.MAX_SESSIONS = 100_000
        router.error_counts = {}
        router.stream_abort_counts = {}
        router.prewarm_failures = 0
        # Deterministic auth/prod-mode state regardless of the host env (the
        # shipped image bakes PREWARM_REQUIRED=1, which would otherwise make
        # every make_app() call fail closed without a METRICS_TOKEN).
        router.PREWARM_REQUIRED = False
        router.METRICS_TOKEN = ""
        router.prewarm = router.PrewarmGate()


class TestFingerprint(RouterTestBase):
    def test_chain_hashes_cumulative_and_prefix_stable(self):
        a = {"role": "user", "content": "hi"}
        b = {"role": "assistant", "content": "hello"}
        cum_ab = router._chain_hashes([a, b])
        cum_a = router._chain_hashes([a])
        self.assertEqual(len(cum_ab), 2)
        # cum[0] depends only on messages[0]; unaffected by later messages.
        self.assertEqual(cum_ab[0], cum_a[0])
        self.assertNotEqual(cum_ab[0], cum_ab[1])

    def test_chain_hashes_key_order_invariant(self):
        m1 = {"role": "user", "content": "x"}
        m2 = {"content": "x", "role": "user"}
        self.assertEqual(router._chain_hashes([m1]), router._chain_hashes([m2]))

    def test_fingerprint_chat_ok(self):
        fp = router._fingerprint(chat_body([{"role": "user", "content": "hi"}]),
                                 "/v1/chat/completions")
        self.assertIsNotNone(fp)
        n, cum = fp
        self.assertEqual(n, 1)
        self.assertEqual(len(cum), 1)

    def test_fingerprint_non_chat_path_is_none(self):
        self.assertIsNone(router._fingerprint(chat_body([{"a": 1}]), "/v1/completions"))

    def test_fingerprint_malformed_body_is_none(self):
        self.assertIsNone(router._fingerprint(b"not json{{", "/v1/chat/completions"))

    def test_fingerprint_empty_or_missing_messages_is_none(self):
        self.assertIsNone(router._fingerprint(b'{"messages": []}', "/v1/chat/completions"))
        self.assertIsNone(router._fingerprint(b'{"foo": 1}', "/v1/chat/completions"))
        self.assertIsNone(router._fingerprint(b'{"messages": "nope"}', "/v1/chat/completions"))


class TestRoutingDecisions(RouterTestBase):
    def test_no_session_header_goes_least_inflight(self):
        router.inflight = [3, 0]   # unique min = backend 1
        idx = router._pick_backend(FakeReq(headers={}), chat_body([{"role": "user", "content": "q"}]))
        self.assertEqual(idx, 1)

    def test_new_session_least_inflight_and_remembered(self):
        router.inflight = [0, 5]   # unique min = backend 0
        body = chat_body([{"role": "user", "content": "hi"}])
        idx = router._pick_backend(sess_req("S1"), body)
        self.assertEqual(idx, 0)
        self.assertEqual(router.new_sessions, 1)
        self.assertEqual(router.sessions["S1"], 0)
        self.assertIn("S1", router.fingerprints)

    def test_sticky_extend_keeps_backend(self):
        router.inflight = [0, 5]
        a = {"role": "user", "content": "hi"}
        b = {"role": "assistant", "content": "hello"}
        first = router._pick_backend(sess_req("S1"), chat_body([a]))
        self.assertEqual(first, 0)
        # Extend the conversation -> must stay on the same backend (sticky hit).
        router.inflight = [9, 0]   # even though backend 1 is now less loaded
        again = router._pick_backend(sess_req("S1"), chat_body([a, b]))
        self.assertEqual(again, 0)
        self.assertEqual(router.sticky_hits, 1)
        self.assertEqual(router.suffix_miss_moves, 0)

    def test_suffix_miss_reset_moves_to_least_inflight(self):
        router.inflight = [0, 5]
        a = {"role": "user", "content": "hi"}
        b = {"role": "assistant", "content": "hello"}
        self.assertEqual(router._pick_backend(sess_req("S1"), chat_body([a, b])), 0)
        # Reset/rewrite: brand new first message -> zero locality -> move.
        router.inflight = [7, 0]   # unique min now backend 1
        moved = router._pick_backend(sess_req("S1"), chat_body([{"role": "user", "content": "totally new"}]))
        self.assertEqual(moved, 1)
        self.assertEqual(router.suffix_miss_moves, 1)
        self.assertEqual(router.sessions["S1"], 1)

    def test_malformed_body_on_known_session_falls_back_to_sticky(self):
        router.inflight = [0, 5]
        router._pick_backend(sess_req("S1"), chat_body([{"role": "user", "content": "hi"}]))
        self.assertEqual(router.sessions["S1"], 0)
        # Unparseable body -> extends defaults True -> stays sticky (no move).
        router.inflight = [9, 0]
        idx = router._pick_backend(sess_req("S1"), b"garbage")
        self.assertEqual(idx, 0)
        self.assertEqual(router.sticky_hits, 1)
        self.assertEqual(router.suffix_miss_moves, 0)


class TestStickyOffPolicy(RouterTestBase):
    def _hashed(self, sess):
        return int.from_bytes(hashlib.md5(sess.encode()).digest()[:8], "big") % router.GPU_COUNT

    def test_consistent_hash_is_stable(self):
        router.SUFFIX_AWARE = False
        sid = "abc-123"
        h = self._hashed(sid)
        first = router._pick_backend(sess_req(sid), chat_body([{"role": "user", "content": "x"}]))
        self.assertEqual(first, h)
        second = router._pick_backend(sess_req(sid), chat_body([{"role": "user", "content": "y"}]))
        self.assertEqual(second, h)  # sticky, no suffix logic

    def test_overload_override_rehomes_new_session(self):
        router.SUFFIX_AWARE = False
        # find a session id that hashes to backend 0
        sid = next(f"sess-{i}" for i in range(1000) if self._hashed(f"sess-{i}") == 0)
        # Make backend 0 heavily overloaded so the guard trips: inflight[0] > 2*min+4
        router.inflight = [20, 0]
        idx = router._pick_backend(sess_req(sid), chat_body([{"role": "user", "content": "x"}]))
        self.assertEqual(idx, 1)               # re-homed to least-inflight
        self.assertEqual(router.override_count, 1)
        self.assertEqual(router.sessions[sid], 1)  # stays stuck to the override


class TestLRUCaps(RouterTestBase):
    def test_sessions_map_evicts_oldest(self):
        router.MAX_SESSIONS = 3
        for i in range(5):
            router._pick_backend(sess_req(f"S{i}"), chat_body([{"role": "user", "content": "x"}]))
        self.assertEqual(len(router.sessions), 3)
        self.assertLessEqual(len(router.fingerprints), 3)
        # oldest (S0, S1) evicted, newest retained
        self.assertNotIn("S0", router.sessions)
        self.assertIn("S4", router.sessions)

    def test_remember_caps_fingerprints(self):
        router.MAX_SESSIONS = 2
        for i in range(4):
            fp = router._fingerprint(chat_body([{"role": "user", "content": str(i)}]),
                                     "/v1/chat/completions")
            router._remember(f"K{i}", 0, fp)
        self.assertEqual(len(router.sessions), 2)
        self.assertEqual(len(router.fingerprints), 2)


class TestPrewarmGate(RouterTestBase):
    def test_initial_not_ready(self):
        g = router.PrewarmGate(required=True)
        self.assertEqual(g.state, "pending")
        self.assertFalse(g.ready)

    def test_running_not_ready(self):
        g = router.PrewarmGate(required=True)
        g.mark_running()
        self.assertEqual(g.state, "running")
        self.assertFalse(g.ready)
        self.assertIsNotNone(g.started_at)

    def test_done_is_ready_regardless_of_required(self):
        for req in (True, False):
            g = router.PrewarmGate(required=req)
            g.mark_running()
            g.mark_done()
            self.assertTrue(g.ready)
            self.assertEqual(g.state, "done")

    def test_skipped_is_always_ready(self):
        # skipped = WARMUP_PROMPT_FILE unset (explicit no-prewarm mode)
        for req in (True, False):
            g = router.PrewarmGate(required=req)
            g.mark_skipped("WARMUP_PROMPT_FILE unset")
            self.assertTrue(g.ready)

    def test_required_failure_holds_503(self):
        # P0: required prewarm failure/timeout must NOT become ready.
        for setter, state in (
            (lambda g: g.mark_failed("boom"), "failed"),
            (lambda g: g.mark_timeout(), "timeout"),
        ):
            g = router.PrewarmGate(required=True, allow_degraded=False)
            setter(g)
            self.assertEqual(g.state, state)
            self.assertFalse(g.ready, f"required {state} must hold /health at 503")

    def test_required_failure_with_degraded_override_is_ready(self):
        for setter, state in (
            (lambda g: g.mark_failed("boom"), "failed"),
            (lambda g: g.mark_timeout(), "timeout"),
        ):
            g = router.PrewarmGate(required=True, allow_degraded=True)
            setter(g)
            self.assertEqual(g.state, state)
            self.assertTrue(g.ready, f"PREWARM_ALLOW_DEGRADED=1 must unlock {state}")

    def test_not_required_failure_is_ready(self):
        for setter in (lambda g: g.mark_failed("boom"), lambda g: g.mark_timeout()):
            g = router.PrewarmGate(required=False, allow_degraded=False)
            setter(g)
            self.assertTrue(g.ready, "non-required failure must be ready (valve)")

    def test_snapshot_shape(self):
        g = router.PrewarmGate(required=True)
        snap = g.snapshot()
        for k in ("state", "ready", "required", "allow_degraded", "detail",
                  "warmup_file", "timeout_s", "elapsed_s"):
            self.assertIn(k, snap)
        self.assertTrue(snap["required"])

    # ---- _prewarm task paths ----

    def test_prewarm_skips_when_file_unset(self):
        router.WARMUP_PROMPT_FILE = ""
        router.prewarm = router.PrewarmGate(required=False)
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "skipped")
        self.assertTrue(router.prewarm.ready)

    def test_prewarm_missing_file_required_holds_503(self):
        # The smoke negative test in code form: file configured but absent,
        # required mode -> failed and NOT ready.
        router.WARMUP_PROMPT_FILE = "/no/such/warmup/file.txt"
        router.prewarm = router.PrewarmGate(required=True, allow_degraded=False)
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "failed")
        self.assertFalse(router.prewarm.ready)

    def test_prewarm_missing_file_with_override_is_ready(self):
        router.WARMUP_PROMPT_FILE = "/no/such/warmup/file.txt"
        router.prewarm = router.PrewarmGate(required=True, allow_degraded=True)
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "failed")
        self.assertTrue(router.prewarm.ready)

    def test_prewarm_missing_file_not_required_is_ready(self):
        router.WARMUP_PROMPT_FILE = "/no/such/warmup/file.txt"
        router.prewarm = router.PrewarmGate(required=False)
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "failed")
        self.assertTrue(router.prewarm.ready)

    def _run_prewarm(self, warm, wait, required, allow_degraded, timeout=5,
                     prompt="shared prefix text"):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write(prompt)
            path = f.name
        self.addCleanup(os.unlink, path)
        router.WARMUP_PROMPT_FILE = path
        router.PREWARM_TIMEOUT_S = timeout
        router.prewarm = router.PrewarmGate(required=required,
                                            allow_degraded=allow_degraded)
        orig_wait, orig_warm = router._wait_healthy, router._warm_one
        router._wait_healthy, router._warm_one = wait, warm
        try:
            asyncio.run(router._prewarm({"client": None}))
        finally:
            router._wait_healthy, router._warm_one = orig_wait, orig_warm
        return router.prewarm

    @staticmethod
    async def _ok_health(client, idx, b):
        return True

    @staticmethod
    async def _bad_health(client, idx, b):
        return False

    @staticmethod
    async def _warm_ok(client, idx, b, prompt):
        return None

    @staticmethod
    async def _warm_hang(client, idx, b, prompt):
        await asyncio.sleep(30)   # far longer than PREWARM_TIMEOUT_S

    @staticmethod
    async def _warm_boom(client, idx, b, prompt):
        raise RuntimeError("backend exploded")

    def test_prewarm_timeout_required_holds_503(self):
        g = self._run_prewarm(self._warm_hang, self._ok_health,
                              required=True, allow_degraded=False, timeout=0.2)
        self.assertEqual(g.state, "timeout")
        self.assertFalse(g.ready)

    def test_prewarm_timeout_with_override_is_ready(self):
        g = self._run_prewarm(self._warm_hang, self._ok_health,
                              required=True, allow_degraded=True, timeout=0.2)
        self.assertEqual(g.state, "timeout")
        self.assertTrue(g.ready)

    def test_prewarm_timeout_not_required_is_ready(self):
        g = self._run_prewarm(self._warm_hang, self._ok_health,
                              required=False, allow_degraded=False, timeout=0.2)
        self.assertEqual(g.state, "timeout")
        self.assertTrue(g.ready)

    def test_prewarm_error_required_holds_503(self):
        g = self._run_prewarm(self._warm_boom, self._ok_health,
                              required=True, allow_degraded=False)
        self.assertEqual(g.state, "failed")
        self.assertFalse(g.ready)

    def test_prewarm_success_marks_done(self):
        g = self._run_prewarm(self._warm_ok, self._ok_health,
                              required=True, allow_degraded=False)
        self.assertEqual(g.state, "done")
        self.assertTrue(g.ready)

    def test_prewarm_failed_when_backends_never_healthy_required(self):
        g = self._run_prewarm(self._warm_ok, self._bad_health,
                              required=True, allow_degraded=False)
        self.assertEqual(g.state, "failed")
        self.assertFalse(g.ready)

    def test_env_default_required_follows_warmup_file(self):
        # PREWARM_REQUIRED defaults: 1 when WARMUP_PROMPT_FILE set, else 0.
        src = open(os.path.join(_HERE, "local_router.py")).read()
        self.assertIn('"1" if WARMUP_PROMPT_FILE else "0"', src)

    # ---- v5 P0/P1 review fixes ----

    def test_prewarm_empty_prompt_file_required_holds_503(self):
        # P0: an empty/whitespace-only warmup prompt warms nothing -> FAILURE.
        g = self._run_prewarm(self._warm_ok, self._ok_health,
                              required=True, allow_degraded=False, prompt="   \n\t")
        self.assertEqual(g.state, "failed")
        self.assertFalse(g.ready)
        self.assertIn("empty", g.detail)

    def test_prewarm_required_explicit_but_file_unset_fails(self):
        # P1: PREWARM_REQUIRED truthy + WARMUP_PROMPT_FILE unset must be a
        # terminal FAILURE (503), not a silent skip.
        router.WARMUP_PROMPT_FILE = ""
        router.prewarm = router.PrewarmGate(required=True, allow_degraded=False)
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "failed")
        self.assertFalse(router.prewarm.ready)
        self.assertIn("WARMUP_PROMPT_FILE", router.prewarm.detail)


class FakeResp:
    """Async-context-manager response for the FakeClient."""

    def __init__(self, status=200, body=None, text=""):
        self.status = status
        self._body = body
        self._text = text

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        if self._body is None:
            raise ValueError("no json body")
        return self._body

    async def text(self):
        return self._text


class FakeClient:
    """Stub aiohttp ClientSession: scripted POST responses + /metrics texts."""

    def __init__(self, post_resps, metrics_texts=(), model_id="fake/model"):
        self.post_resps = list(post_resps)
        self.metrics_texts = list(metrics_texts)
        self.model_id = model_id

    def post(self, url, **kw):
        return self.post_resps.pop(0)

    def get(self, url, **kw):
        if url.endswith("/v1/models"):
            return FakeResp(200, {"data": [{"id": self.model_id}]})
        if url.endswith("/metrics"):
            text = self.metrics_texts.pop(0) if self.metrics_texts else ""
            return FakeResp(200, None, text)
        return FakeResp(404)


def _metrics(hits, queries):
    return (f"vllm:prefix_cache_hits_total {hits}\n"
            f"vllm:prefix_cache_queries_total {queries}\n")


def _ok_body(prompt_tokens=100, cached_tokens=None):
    usage = {"prompt_tokens": prompt_tokens}
    if cached_tokens is not None:
        usage["prompt_tokens_details"] = {"cached_tokens": cached_tokens}
    return {"choices": [{"text": "x"}], "usage": usage}


class TestWarmOneValidation(RouterTestBase):
    """P0 review fix: _warm_one must FAIL on bad status / no cache evidence."""

    B = "http://127.0.0.1:8100"

    def _warm(self, client):
        asyncio.run(router._warm_one(client, 0, self.B, "shared prefix"))

    def test_warmup_400_status_raises(self):
        client = FakeClient([FakeResp(400, {"error": "bad request"}),
                             FakeResp(400, {"error": "bad request"})])
        with self.assertRaisesRegex(RuntimeError, r"status.*400"):
            self._warm(client)

    def test_warmup_500_status_raises(self):
        # First request 200, second 500 -> still a failure.
        client = FakeClient([FakeResp(200, _ok_body(100, 0)),
                             FakeResp(500, {"error": "boom"})])
        with self.assertRaisesRegex(RuntimeError, r"status.*500"):
            self._warm(client)

    def test_zero_cached_tokens_second_response_raises(self):
        client = FakeClient([FakeResp(200, _ok_body(100, 0)),
                             FakeResp(200, _ok_body(100, 0))])
        with self.assertRaisesRegex(RuntimeError, "NOT served from prefix cache"):
            self._warm(client)

    def test_cached_below_90pct_raises(self):
        client = FakeClient([FakeResp(200, _ok_body(100, 0)),
                             FakeResp(200, _ok_body(100, 80))])
        with self.assertRaisesRegex(RuntimeError, "NOT served from prefix cache"):
            self._warm(client)

    def test_happy_path_cached_tokens_present(self):
        client = FakeClient([FakeResp(200, _ok_body(100, 0)),
                             FakeResp(200, _ok_body(100, 96))])
        self._warm(client)   # no raise

    def test_metrics_fallback_hit_delta_accepts(self):
        # usage lacks cached_tokens -> /metrics prefix_cache_hits delta counts.
        client = FakeClient([FakeResp(200, _ok_body(100)),
                             FakeResp(200, _ok_body(100))],
                            metrics_texts=[_metrics(5, 10), _metrics(105, 210)])
        self._warm(client)   # no raise

    def test_no_cached_tokens_and_no_metrics_delta_raises(self):
        client = FakeClient([FakeResp(200, _ok_body(100)),
                             FakeResp(200, _ok_body(100))],
                            metrics_texts=[_metrics(5, 10), _metrics(5, 12)])
        with self.assertRaisesRegex(RuntimeError, "no prefix-cache evidence"):
            self._warm(client)

    def test_400_end_to_end_prewarm_failed_holds_503(self):
        # Full _prewarm path with a real _warm_one hitting a 400 backend.
        import tempfile as _tf
        with _tf.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("shared prefix text")
            path = f.name
        self.addCleanup(os.unlink, path)
        router.WARMUP_PROMPT_FILE = path
        router.PREWARM_TIMEOUT_S = 5
        router.BACKENDS = [self.B]
        router.GPU_COUNT = 1
        router.prewarm = router.PrewarmGate(required=True, allow_degraded=False)
        client = FakeClient([FakeResp(400, {"error": "bad"}),
                             FakeResp(400, {"error": "bad"})])
        orig_wait = router._wait_healthy

        async def _ok(c, i, b):
            return True
        router._wait_healthy = _ok
        try:
            asyncio.run(router._prewarm({"client": client}))
        finally:
            router._wait_healthy = orig_wait
        self.assertEqual(router.prewarm.state, "failed")
        self.assertFalse(router.prewarm.ready)


_BACKEND_METRICS_0 = """\
# HELP vllm:prefix_cache_hits_total Prefix cache hits.
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="g"} 10
# HELP vllm:e2e_request_latency_seconds End-to-end latency.
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{le="0.1"} 3
vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 7
vllm:e2e_request_latency_seconds_sum 1.5
vllm:e2e_request_latency_seconds_count 7
# HELP vllm:num_requests_running Running requests.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 2
"""

_BACKEND_METRICS_1 = """\
# HELP vllm:prefix_cache_hits_total Prefix cache hits.
# TYPE vllm:prefix_cache_hits_total counter
vllm:prefix_cache_hits_total{model_name="g"} 20
# HELP vllm:e2e_request_latency_seconds End-to-end latency.
# TYPE vllm:e2e_request_latency_seconds histogram
vllm:e2e_request_latency_seconds_bucket{le="0.1"} 5
vllm:e2e_request_latency_seconds_bucket{le="+Inf"} 9
vllm:e2e_request_latency_seconds_sum 2.5
vllm:e2e_request_latency_seconds_count 9
# HELP vllm:num_requests_running Running requests.
# TYPE vllm:num_requests_running gauge
vllm:num_requests_running 4
"""


class TestMetricsAggregation(RouterTestBase):
    def test_relabel_injects_backend_first_label(self):
        self.assertEqual(
            router._relabel_line('m{le="0.1"} 5', 1), 'm{backend="1",le="0.1"} 5')
        self.assertEqual(router._relabel_line("m 3.0", 0), 'm{backend="0"} 3.0')
        # empty label set must not leave a dangling comma
        self.assertEqual(router._relabel_line("m{} 3", 2), 'm{backend="2"} 3')

    def test_sample_name_parsing(self):
        self.assertEqual(router._sample_name('a:b_c{le="1"} 5'), "a:b_c")
        self.assertEqual(router._sample_name("a:b_c 5"), "a:b_c")

    def test_backend_label_correctness(self):
        agg = router._aggregate_backend_metrics(
            [(0, _BACKEND_METRICS_0), (1, _BACKEND_METRICS_1)])
        self.assertIn('vllm:prefix_cache_hits_total{backend="0",model_name="g"} 10', agg)
        self.assertIn('vllm:prefix_cache_hits_total{backend="1",model_name="g"} 20', agg)
        self.assertIn('vllm:num_requests_running{backend="0"} 2', agg)
        self.assertIn('vllm:num_requests_running{backend="1"} 4', agg)

    def test_help_type_emitted_once_per_family(self):
        agg = router._aggregate_backend_metrics(
            [(0, _BACKEND_METRICS_0), (1, _BACKEND_METRICS_1)])
        self.assertEqual(agg.count("# TYPE vllm:prefix_cache_hits_total counter"), 1)
        self.assertEqual(agg.count("# HELP vllm:prefix_cache_hits_total"), 1)
        self.assertEqual(agg.count("# TYPE vllm:e2e_request_latency_seconds histogram"), 1)

    def test_histogram_buckets_passthrough_not_summed(self):
        agg = router._aggregate_backend_metrics(
            [(0, _BACKEND_METRICS_0), (1, _BACKEND_METRICS_1)])
        # both replicas' bucket values kept verbatim, never merged into 8
        self.assertIn('vllm:e2e_request_latency_seconds_bucket{backend="0",le="0.1"} 3', agg)
        self.assertIn('vllm:e2e_request_latency_seconds_bucket{backend="1",le="0.1"} 5', agg)
        self.assertNotIn("le=\"0.1\"} 8", agg)
        # _sum/_count also stay per-backend
        self.assertIn('vllm:e2e_request_latency_seconds_sum{backend="0"} 1.5', agg)
        self.assertIn('vllm:e2e_request_latency_seconds_count{backend="1"} 9', agg)
        # histogram suffix samples grouped under their family's TYPE line
        type_pos = agg.index("# TYPE vllm:e2e_request_latency_seconds histogram")
        bucket_pos = agg.index("vllm:e2e_request_latency_seconds_bucket")
        self.assertLess(type_pos, bucket_pos)

    def test_scrape_failure_backend_contributes_nothing(self):
        agg = router._aggregate_backend_metrics([(0, _BACKEND_METRICS_0), (1, None)])
        self.assertIn('vllm:num_requests_running{backend="0"} 2', agg)
        self.assertNotIn('backend="1"', agg)

    def test_metrics_handler_end_to_end(self):
        router.GPU_COUNT = 2
        router.BACKENDS = ["http://127.0.0.1:8100", "http://127.0.0.1:8101"]
        router.inflight = [1, 0]
        router.total_reqs = [5, 7]
        client = FakeClient([], metrics_texts=[_BACKEND_METRICS_0, _BACKEND_METRICS_1])
        req = type("R", (), {"app": {"client": client}})()
        resp = asyncio.run(router.metrics(req))
        body = resp.body.decode()
        # router-native + backend passthrough both present
        self.assertIn('router_requests_total{backend="0"} 5', body)
        self.assertIn('router_requests_total{backend="1"} 7', body)
        self.assertIn('router_inflight{backend="0"} 1', body)
        self.assertIn('router_backend_up{backend="0"} 1', body)
        self.assertIn('vllm:prefix_cache_hits_total{backend="1",model_name="g"} 20', body)
        self.assertEqual(resp.headers["Content-Type"], router.PROM_CONTENT_TYPE)

    def test_metrics_handler_marks_failed_backend_down(self):
        router.GPU_COUNT = 2
        router.BACKENDS = ["http://127.0.0.1:8100", "http://127.0.0.1:8101"]

        class HalfDownClient(FakeClient):
            def get(self, url, **kw):
                if url.startswith("http://127.0.0.1:8101") and url.endswith("/metrics"):
                    return FakeResp(503, None, "")
                return super().get(url, **kw)

        client = HalfDownClient([], metrics_texts=[_BACKEND_METRICS_0])
        req = type("R", (), {"app": {"client": client}})()
        body = asyncio.run(router.metrics(req)).body.decode()
        self.assertIn('router_backend_up{backend="0"} 1', body)
        self.assertIn('router_backend_up{backend="1"} 0', body)


class TestRouterNativeMetrics(RouterTestBase):
    def test_stickiness_counters_rendered(self):
        router.sticky_hits = 11
        router.suffix_miss_moves = 3
        router.new_sessions = 5
        router.override_count = 2
        out = router._render_router_metrics()
        self.assertIn("router_sticky_hits_total 11", out)
        self.assertIn("router_suffix_miss_moves_total 3", out)
        self.assertIn("router_new_sessions_total 5", out)
        self.assertIn("router_overrides_total 2", out)

    def test_stickiness_counters_track_routing_decisions(self):
        router.inflight = [0, 5]
        a = {"role": "user", "content": "hi"}
        b = {"role": "assistant", "content": "hello"}
        router._pick_backend(sess_req("S1"), chat_body([a]))          # new
        router.inflight = [9, 0]
        router._pick_backend(sess_req("S1"), chat_body([a, b]))       # sticky hit
        router._pick_backend(sess_req("S1"), chat_body([{"role": "user", "content": "reset"}]))  # miss
        out = router._render_router_metrics()
        self.assertIn("router_new_sessions_total 1", out)
        self.assertIn("router_sticky_hits_total 1", out)
        self.assertIn("router_suffix_miss_moves_total 1", out)

    def test_error_counters_rendered_by_kind_and_code(self):
        router._bump_error("upstream", 500)
        router._bump_error("upstream", 500)
        router._bump_error("proxy", 502)
        out = router._render_router_metrics()
        self.assertIn('router_errors_total{kind="upstream",code="500"} 2', out)
        self.assertIn('router_errors_total{kind="proxy",code="502"} 1', out)

    def test_error_counters_default_zero_line(self):
        out = router._render_router_metrics()
        self.assertIn('router_errors_total{kind="none",code="0"} 0', out)

    def test_inflight_and_requests_gauges(self):
        router.inflight = [2, 3]
        router.total_reqs = [40, 41]
        out = router._render_router_metrics()
        self.assertIn('router_inflight{backend="0"} 2', out)
        self.assertIn('router_inflight{backend="1"} 3', out)
        self.assertIn('router_requests_total{backend="0"} 40', out)
        self.assertIn(f"router_gpu_count {router.GPU_COUNT}", out)


class TestPrewarmMetricsGauge(RouterTestBase):
    def test_prewarm_state_gauge_one_hot(self):
        router.prewarm = router.PrewarmGate(required=True)
        router.prewarm.mark_running()
        out = router._render_router_metrics()
        self.assertIn('router_prewarm_state{state="running"} 1', out)
        self.assertIn('router_prewarm_state{state="done"} 0', out)
        self.assertIn("router_prewarm_ready 0", out)

    def test_prewarm_done_ready_gauge(self):
        router.prewarm = router.PrewarmGate(required=True)
        router.prewarm.mark_running()
        router.prewarm.mark_done()
        out = router._render_router_metrics()
        self.assertIn('router_prewarm_state{state="done"} 1', out)
        self.assertIn("router_prewarm_ready 1", out)

    def test_prewarm_failures_counter_increments(self):
        self.assertEqual(router.prewarm_failures, 0)
        router.prewarm = router.PrewarmGate(required=True)
        router.prewarm.mark_failed("boom")
        router.prewarm = router.PrewarmGate(required=True)
        router.prewarm.mark_timeout()
        self.assertEqual(router.prewarm_failures, 2)
        out = router._render_router_metrics()
        self.assertIn("router_prewarm_failures_total 2", out)
        # gate held at 503 -> ready gauge 0
        self.assertIn("router_prewarm_ready 0", out)

    def test_prewarm_state_transitions_pending_to_failed(self):
        g = router.PrewarmGate(required=True)
        router.prewarm = g
        self.assertIn('router_prewarm_state{state="pending"} 1',
                      router._render_router_metrics())
        g.mark_running()
        self.assertIn('router_prewarm_state{state="running"} 1',
                      router._render_router_metrics())
        g.mark_failed("x")
        out = router._render_router_metrics()
        self.assertIn('router_prewarm_state{state="failed"} 1', out)
        self.assertIn('router_prewarm_state{state="running"} 0', out)


# =====================================================================
# audit/prod-readiness additions
# =====================================================================

class _FakeStreamResponse:
    """Records prepare/write/write_eof without needing a real transport."""

    def __init__(self, status=200):
        self.status = status
        self.headers = {}
        self.prepared = False
        self.eof = False
        self.force_closed = False
        self.written = []

    async def prepare(self, req):
        self.prepared = True

    async def write(self, chunk):
        self.written.append(chunk)

    async def write_eof(self):
        self.eof = True

    def force_close(self):
        self.force_closed = True


class _FakeTransport:
    def __init__(self):
        self.aborted = False

    def abort(self):
        self.aborted = True


class _FakeUp:
    """Upstream response CM: yields chunks then optionally raises mid-stream."""

    def __init__(self, status=200, headers=None, chunks=None, exc=None):
        self.status = status
        self.headers = headers or {}
        self._chunks = chunks if chunks is not None else [b"data: a\n\n"]
        self._exc = exc
        self.content = self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *e):
        return False

    async def iter_any(self):
        for c in self._chunks:
            yield c
        if self._exc is not None:
            raise self._exc


class _ReqCM:
    def __init__(self, up, aenter_exc):
        self._up = up
        self._aenter_exc = aenter_exc

    async def __aenter__(self):
        if self._aenter_exc is not None:
            raise self._aenter_exc
        return self._up

    async def __aexit__(self, *e):
        return False


class _FakeReqClient:
    def __init__(self, up=None, aenter_exc=None):
        self._up = up
        self._aenter_exc = aenter_exc

    def request(self, method, url, data=None, headers=None):
        return _ReqCM(self._up, self._aenter_exc)


class _ProxyReq:
    def __init__(self, client, headers=None,
                 body=b'{"messages":[{"role":"user","content":"hi"}]}'):
        self.method = "POST"
        self.headers = headers or {}
        self.rel_url = type("U", (), {"path": "/v1/chat/completions",
                                      "path_qs": "/v1/chat/completions"})()
        self.app = {"client": client}
        self.transport = _FakeTransport()
        self._body = body

    async def read(self):
        return self._body


class TestProxyResilience(RouterTestBase):
    """Spike/hang survival: mid-stream backend stalls must free the slot and be
    counted, and a pre-stream failure must 502 -- never wedge or crash."""

    def setUp(self):
        super().setUp()
        self._orig_sr = router.web.StreamResponse
        router.web.StreamResponse = _FakeStreamResponse
        router.error_counts = {}

    def tearDown(self):
        router.web.StreamResponse = self._orig_sr

    def test_midstream_stall_hard_aborts_counts_error_frees_slot(self):
        # sock_read timeout after 200: the client connection must be HARD
        # ABORTED (no clean EOF / no terminating chunk) so SDKs raise an
        # error instead of treating the truncated body as success.
        up = _FakeUp(status=200, headers={"content-type": "text/event-stream"},
                     chunks=[b"chunk1"], exc=asyncio.TimeoutError())
        client = _FakeReqClient(up=up)
        req = _ProxyReq(client, headers={"x-session-id": "S"})
        resp = asyncio.run(router.proxy(req))
        self.assertIsInstance(resp, _FakeStreamResponse)
        self.assertTrue(resp.prepared)
        self.assertFalse(resp.eof)                      # NEVER a clean EOF
        self.assertTrue(resp.force_closed)
        self.assertTrue(req.transport.aborted)          # TCP hard-close (RST)
        self.assertEqual(resp.written, [b"chunk1"])
        self.assertEqual(router.error_counts.get(("proxy", "502")), 1)
        self.assertEqual(
            router.stream_abort_counts.get("upstream_timeout"), 1)
        self.assertEqual(router.inflight, [0, 0])       # slot freed

    def test_midstream_nontimeout_abort_reason_upstream_error(self):
        up = _FakeUp(status=200, chunks=[b"c"], exc=ConnectionError("RST"))
        client = _FakeReqClient(up=up)
        req = _ProxyReq(client, headers={"x-session-id": "S"})
        resp = asyncio.run(router.proxy(req))
        self.assertFalse(resp.eof)
        self.assertTrue(req.transport.aborted)
        self.assertEqual(router.stream_abort_counts.get("upstream_error"), 1)

    def test_stream_aborts_counter_rendered_in_metrics(self):
        router.stream_abort_counts = {"upstream_timeout": 2}
        text = router._render_router_metrics()
        self.assertIn(
            'router_stream_aborts_total{reason="upstream_timeout"} 2', text)
        router.stream_abort_counts = {}
        self.assertIn('router_stream_aborts_total{reason="none"} 0',
                      router._render_router_metrics())

    def test_prestream_failure_returns_502_frees_slot(self):
        client = _FakeReqClient(aenter_exc=RuntimeError("connect refused"))
        req = _ProxyReq(client, headers={"x-session-id": "S"})
        resp = asyncio.run(router.proxy(req))
        self.assertEqual(resp.status, 502)
        self.assertEqual(router.error_counts.get(("proxy", "502")), 1)
        self.assertEqual(router.inflight, [0, 0])

    def test_cancelled_error_propagates_and_frees_slot(self):
        # Client disconnect mid-stream -> CancelledError must NOT be swallowed
        # (aiohttp needs it to abort the upstream), but the slot must free.
        up = _FakeUp(chunks=[b"x"], exc=asyncio.CancelledError())
        client = _FakeReqClient(up=up)
        req = _ProxyReq(client, headers={"x-session-id": "S"})
        with self.assertRaises(asyncio.CancelledError):
            asyncio.run(router.proxy(req))
        self.assertEqual(router.inflight, [0, 0])

    def test_client_timeout_has_sock_read(self):
        async def _mk():
            app = await router.make_app()
            to = app["client"].timeout
            await app["client"].close()
            return to
        to = asyncio.run(_mk())
        self.assertEqual(to.sock_read, router.PROXY_SOCK_READ_TIMEOUT_S)
        self.assertEqual(to.sock_connect, 10)


class TestMidStreamAbortRealHTTP(RouterTestBase):
    """Real-socket proof that a mid-stream upstream timeout is CLIENT-VISIBLE
    as an error (aborted chunked stream), never a truncated 200 success."""

    def test_midstream_timeout_is_client_visible_error_real_http(self):
        # END-TO-END over real sockets: a mock backend sends 200 + one SSE
        # chunk then stalls past sock_read; a real aiohttp client reading
        # through the real router app MUST get an exception, not short-success.
        async def run():
            from aiohttp import web as aweb, ClientSession, ClientTimeout
            from aiohttp.test_utils import TestServer

            async def stall(request):
                r = aweb.StreamResponse(status=200)
                r.headers["content-type"] = "text/event-stream"
                await r.prepare(request)
                await r.write(b"data: first\n\n")
                await asyncio.sleep(30)          # > sock_read below
                return r

            backend_app = aweb.Application()
            backend_app.router.add_post("/v1/chat/completions", stall)
            backend = TestServer(backend_app)
            await backend.start_server()

            router.BACKENDS = [f"http://127.0.0.1:{backend.port}"] * 2
            router_app = aweb.Application()
            router_app.router.add_post("/v1/chat/completions", router.proxy)
            router_app["client"] = ClientSession(
                timeout=ClientTimeout(total=None, sock_connect=5,
                                      sock_read=0.3))
            rsrv = TestServer(router_app)
            await rsrv.start_server()
            try:
                async with ClientSession() as c:
                    async with c.post(
                            f"http://127.0.0.1:{rsrv.port}/v1/chat/completions",
                            json={"messages": [{"role": "user",
                                                "content": "hi"}]},
                            headers={"x-session-id": "S"}) as r:
                        assert r.status == 200      # headers were sent
                        got_error = False
                        try:
                            while True:
                                chunk = await r.content.read(65536)
                                if not chunk:       # clean EOF = the bug
                                    break
                        except Exception:           # noqa: BLE001
                            got_error = True
                        return got_error
            finally:
                await router_app["client"].close()
                await rsrv.close()
                await backend.close()

        self.assertTrue(asyncio.run(run()),
                        "client saw clean EOF (short success) instead of an "
                        "error on mid-stream upstream timeout")
        self.assertEqual(router.stream_abort_counts.get("upstream_timeout"), 1)


class TestOperationalEndpointAuth(RouterTestBase):
    """METRICS_TOKEN gates /metrics + /router/stats (401 without the bearer,
    200 with); /health stays unauthenticated for LB probes; unset = open."""

    def _run_app(self, token, check):
        async def run():
            from aiohttp import ClientSession
            from aiohttp.test_utils import TestServer
            old = router.METRICS_TOKEN
            router.METRICS_TOKEN = token
            try:
                app = await router.make_app()
                srv = TestServer(app)
                await srv.start_server()
                try:
                    async with ClientSession() as c:
                        return await check(c, f"http://127.0.0.1:{srv.port}")
                finally:
                    await srv.close()
            finally:
                router.METRICS_TOKEN = old
        return asyncio.run(run())

    def test_401_without_token_and_200_with(self):
        async def check(c, base):
            out = {}
            for path in ("/metrics", "/router/stats"):
                async with c.get(base + path) as r:
                    out[path + ":none"] = r.status
                async with c.get(base + path,
                                 headers={"X-Metrics-Token": "wrong"}) as r:
                    out[path + ":wrong"] = r.status
                async with c.get(base + path,
                                 headers={"X-Metrics-Token": "sekrit"}) as r:
                    out[path + ":xtok"] = r.status
                async with c.get(base + path,
                                 headers={"Authorization": "Bearer sekrit"}) as r:
                    out[path + ":bearer"] = r.status
                async with c.get(base + path,
                                 headers={"Authorization": "Bearer wrong"}) as r:
                    out[path + ":badbearer"] = r.status
            return out
        out = self._run_app("sekrit", check)
        for path in ("/metrics", "/router/stats"):
            self.assertEqual(out[path + ":none"], 401)
            self.assertEqual(out[path + ":wrong"], 401)
            self.assertEqual(out[path + ":badbearer"], 401)
            self.assertEqual(out[path + ":xtok"], 200)     # primary header
            self.assertEqual(out[path + ":bearer"], 200)   # dev fallback

    def test_prod_mode_fails_closed_without_token(self):
        # PREWARM_REQUIRED=1 (production marker) + no METRICS_TOKEN
        # -> startup must FAIL, never silently serve open ops endpoints.
        async def boot():
            old_req = router.PREWARM_REQUIRED
            router.PREWARM_REQUIRED = True
            try:
                app = await router.make_app()
                await app["client"].close()
                return "started"
            finally:
                router.PREWARM_REQUIRED = old_req
        old = router.METRICS_TOKEN
        router.METRICS_TOKEN = ""
        try:
            with self.assertRaises(SystemExit):
                asyncio.run(boot())
        finally:
            router.METRICS_TOKEN = old

    def test_prod_mode_starts_with_token(self):
        async def boot():
            old_req = router.PREWARM_REQUIRED
            router.PREWARM_REQUIRED = True
            try:
                app = await router.make_app()
                await app["client"].close()
                return True
            finally:
                router.PREWARM_REQUIRED = old_req
        old = router.METRICS_TOKEN
        router.METRICS_TOKEN = "sekrit"
        try:
            self.assertTrue(asyncio.run(boot()))
        finally:
            router.METRICS_TOKEN = old

    def test_health_unaffected_by_token(self):
        async def check(c, base):
            async with c.get(base + "/health") as r:
                return r.status
        # /health must answer without auth (503 while warming or 200 — never 401)
        self.assertIn(self._run_app("sekrit", check), (200, 503))

    def test_open_when_token_unset(self):
        async def check(c, base):
            async with c.get(base + "/metrics") as r:
                return r.status
        self.assertEqual(self._run_app("", check), 200)


class TestEntrypointSupervision(unittest.TestCase):
    """serve-entrypoint.sh runs under `set -e`; a bare `wait -n` on a crashed
    child exits the script BEFORE shutdown/reap. Prove the guard exists and
    that the guarded construct actually runs the cleanup path."""

    _EP = os.path.join(_HERE, "serve-entrypoint.sh")

    @staticmethod
    def _modern_bash():
        """bash >= 4.3 (`wait -n`); macOS system bash is 3.2."""
        import shutil as _sh
        import subprocess as _sp
        for cand in ("/opt/homebrew/bin/bash", "/usr/local/bin/bash",
                     _sh.which("bash")):
            if not cand or not os.path.exists(cand):
                continue
            v = _sp.run([cand, "-c", 'echo "${BASH_VERSINFO[0]}.${BASH_VERSINFO[1]}"'],
                        capture_output=True, text=True).stdout.strip()
            try:
                major, minor = (int(x) for x in v.split(".")[:2])
            except ValueError:
                continue
            if (major, minor) >= (4, 3):
                return cand
        return None

    def test_wait_n_is_errexit_guarded_in_entrypoint(self):
        src = open(self._EP).read()
        self.assertIn('if wait -n "${pids[@]}"; then ec=0; else ec=$?; fi', src)
        self.assertNotRegex(src, r'^\s*wait -n "\$\{pids\[@\]\}"\s*$',
                            "bare wait -n under set -e skips cleanup")

    def test_guarded_supervision_runs_cleanup_under_errexit(self):
        import subprocess
        bash = self._modern_bash()
        if not bash:
            self.skipTest("needs bash >= 4.3 (wait -n); container bash is modern")
        script = r'''
set -euo pipefail
pids=()
shutdown() { echo "CLEANUP_RAN: signalling ${pids[*]}"; kill -TERM "${pids[@]}" 2>/dev/null || true; }
trap shutdown TERM INT
sleep 60 & pids+=($!)
sleep 60 & pids+=($!)
( sleep 0.2; kill -9 "${pids[0]}" ) &
if wait -n "${pids[@]}"; then ec=0; else ec=$?; fi
echo "SUPERVISOR_SAW_EXIT code=$ec"
shutdown
wait 2>/dev/null || true
# prove zero unreaped children of THIS shell remain (-x sleep: the workers;
# a bare `pgrep -P $$` would count this command-substitution subshell itself;
# `|| true` because pgrep exits 1 on no-match, which errexit+pipefail would
# otherwise turn into a script abort -- exactly when the test should PASS)
leftover=$( (pgrep -P $$ -x sleep || true) | wc -l | tr -d ' ')
echo "LEFTOVER_CHILDREN=$leftover"
echo "ALL_REAPED_EXIT=$ec"
exit "$ec"
'''
        p = subprocess.run([bash, "-c", script], capture_output=True,
                           text=True, timeout=30)
        self.assertIn("SUPERVISOR_SAW_EXIT code=137", p.stdout)
        self.assertIn("CLEANUP_RAN", p.stdout)
        self.assertIn("LEFTOVER_CHILDREN=0", p.stdout)
        self.assertEqual(p.returncode, 137)

    def test_clean_child_exit_without_sigterm_is_nonzero(self):
        # A worker exiting 0 unexpectedly must still exit the container
        # NONZERO (platform restart); SIGTERM shutdown must exit 0.
        import subprocess
        bash = self._modern_bash()
        if not bash:
            self.skipTest("needs bash >= 4.3 (wait -n); container bash is modern")
        script = r'''
set -euo pipefail
pids=(); got_term=0
shutdown() { kill -TERM "${pids[@]}" 2>/dev/null || true; }
on_term() { got_term=1; shutdown; }
trap on_term TERM INT
sleep 0.2 & pids+=($!)          # exits CLEANLY, unexpectedly
sleep 60 & pids+=($!)
if wait -n "${pids[@]}"; then ec=0; else ec=$?; fi
if [ "$got_term" -eq 1 ]; then ec=0; elif [ "$ec" -eq 0 ]; then echo FORCED_NONZERO; ec=1; fi
shutdown; wait 2>/dev/null || true
exit "$ec"
'''
        p = subprocess.run([bash, "-c", script], capture_output=True,
                           text=True, timeout=30)
        self.assertIn("FORCED_NONZERO", p.stdout)
        self.assertEqual(p.returncode, 1)

    def test_sigterm_shutdown_exits_zero(self):
        import subprocess
        bash = self._modern_bash()
        if not bash:
            self.skipTest("needs bash >= 4.3 (wait -n); container bash is modern")
        script = r'''
set -euo pipefail
pids=(); got_term=0
shutdown() { kill -TERM "${pids[@]}" 2>/dev/null || true; }
on_term() { got_term=1; shutdown; }
trap on_term TERM INT
sleep 60 & pids+=($!)
sleep 60 & pids+=($!)
( sleep 0.2; kill -TERM $$ ) &   # platform-style SIGTERM to the supervisor
if wait -n "${pids[@]}"; then ec=0; else ec=$?; fi
if [ "$got_term" -eq 1 ]; then echo TERM_CLEAN; ec=0; elif [ "$ec" -eq 0 ]; then ec=1; fi
shutdown; wait 2>/dev/null || true
exit "$ec"
'''
        p = subprocess.run([bash, "-c", script], capture_output=True,
                           text=True, timeout=30)
        self.assertIn("TERM_CLEAN", p.stdout)
        self.assertEqual(p.returncode, 0)

    def test_exit_semantics_present_in_entrypoint(self):
        src = open(self._EP).read()
        self.assertIn('got_term', src)
        self.assertIn('forcing nonzero exit', src)
        self.assertIn('SIGTERM-initiated shutdown -> exiting 0', src)

    def test_unguarded_wait_n_skips_cleanup_demonstrates_bug(self):
        import subprocess
        bash = self._modern_bash()
        if not bash:
            self.skipTest("needs bash >= 4.3 (wait -n); container bash is modern")
        script = r'''
set -euo pipefail
pids=()
sleep 60 & pids+=($!)
( sleep 0.2; kill -9 "${pids[0]}" ) &
wait -n "${pids[@]}"
ec=$?
echo "CLEANUP_RAN"
'''
        p = subprocess.run([bash, "-c", script], capture_output=True,
                           text=True, timeout=30)
        self.assertNotIn("CLEANUP_RAN", p.stdout)   # errexit killed the script
        self.assertEqual(p.returncode, 137)


class TestLeakGauges(RouterTestBase):
    """Prod-readiness leak/saturation gauges (will-we-notice signals)."""

    def test_disk_gauges_rendered(self):
        orig = router._disk_usage
        router._disk_usage = lambda path=None: (123, 456)
        try:
            out = router._render_router_metrics()
        finally:
            router._disk_usage = orig
        self.assertIn("router_disk_free_bytes 123", out)
        self.assertIn("router_disk_total_bytes 456", out)

    def test_disk_gauges_absent_when_unavailable(self):
        orig = router._disk_usage
        router._disk_usage = lambda path=None: (None, None)
        try:
            out = router._render_router_metrics()
        finally:
            router._disk_usage = orig
        self.assertNotIn("router_disk_free_bytes", out)

    def test_container_rss_gauge_rendered(self):
        orig = router._container_rss_bytes
        router._container_rss_bytes = lambda: 789
        try:
            out = router._render_router_metrics()
        finally:
            router._container_rss_bytes = orig
        self.assertIn("router_container_rss_bytes 789", out)

    def test_container_rss_gauge_absent_off_linux(self):
        orig = router._container_rss_bytes
        router._container_rss_bytes = lambda: None
        try:
            out = router._render_router_metrics()
        finally:
            router._container_rss_bytes = orig
        self.assertNotIn("router_container_rss_bytes", out)

    def test_uptime_gauge_present(self):
        self.assertIn("router_uptime_seconds", router._render_router_metrics())

    def test_disk_usage_real_returns_ints(self):
        free, total = router._disk_usage("/")
        self.assertIsInstance(free, int)
        self.assertIsInstance(total, int)
        self.assertGreater(total, 0)

    def test_stats_includes_leak_fields(self):
        req = type("R", (), {"app": {"client": None}})()
        body = json.loads(asyncio.run(router.stats(req)).body.decode())
        self.assertIn("uptime_s", body)
        self.assertIn("disk_free_bytes", body)
        self.assertIn("container_rss_bytes", body)


class TestDualServedModelNames(RouterTestBase):
    """Next-build rename: primary wonderful/gemma-4-31b-it + back-compat alias
    wonderful/gemma-ttfs. The router must (a) default to both names with the
    NEW name primary, and (b) treat the request `model` field as opaque —
    routing decisions and forwarded bytes are identical for either name."""

    NEW = "wonderful/gemma-4-31b-it"
    OLD = "wonderful/gemma-ttfs"

    def test_default_names_new_primary_old_alias(self):
        names = router._parse_served_model_names(None)
        self.assertEqual(names, [self.NEW, self.OLD])
        self.assertEqual(router._parse_served_model_names("")[0], self.NEW)

    def test_env_override_space_separated(self):
        self.assertEqual(router._parse_served_model_names("a/b c/d"),
                         ["a/b", "c/d"])

    def test_module_primary_is_first_name(self):
        # SERVED_MODEL_NAME (the /v1/models prewarm fallback) = FIRST name.
        self.assertEqual(router.SERVED_MODEL_NAME, router.SERVED_MODEL_NAMES[0])

    def test_routing_is_model_name_agnostic(self):
        # Same session + same messages, model field old vs new -> identical
        # sticky decision (fingerprint covers `messages` only, never `model`).
        msgs = [{"role": "user", "content": "hi"}]
        for model in (self.OLD, self.NEW):
            body = json.dumps({"model": model, "messages": msgs}).encode()
            idx = router._pick_backend(sess_req("S-dual"), body)
            self.assertEqual(idx, router.sessions["S-dual"])
        self.assertEqual(router.sticky_hits, 1)   # second call = sticky extend


class TestSamplingParamPassthrough(RouterTestBase):
    """Itzik param verification, router leg: top_p / top_k / temperature /
    thinking-related fields must reach the backend BYTE-IDENTICALLY for both
    served model names — the router never parses-and-reserializes the body."""

    PARAMS = {"temperature": 2.0, "top_p": 0.33, "top_k": 7,
              "chat_template_kwargs": {"thinking": True},
              "tools": [{"type": "function",
                         "function": {"name": "get_weather",
                                      "parameters": {"type": "object"}}}],
              "tool_choice": "auto"}

    def _echo_roundtrip(self, model_name):
        """Post a param-laden body through the REAL router.proxy over real
        sockets to an echo backend; return (status, bytes the backend saw)."""
        async def run():
            from aiohttp import web as aweb, ClientSession, ClientTimeout
            from aiohttp.test_utils import TestServer

            seen = {}

            async def echo(request):
                seen["body"] = await request.read()
                return aweb.json_response({"ok": True})

            backend_app = aweb.Application()
            backend_app.router.add_post("/v1/chat/completions", echo)
            backend = TestServer(backend_app)
            await backend.start_server()

            router.BACKENDS = [f"http://127.0.0.1:{backend.port}"] * 2
            router_app = aweb.Application()
            router_app.router.add_post("/v1/chat/completions", router.proxy)
            router_app["client"] = ClientSession(
                timeout=ClientTimeout(total=None, sock_connect=5, sock_read=10))
            rsrv = TestServer(router_app)
            await rsrv.start_server()
            try:
                body = dict(self.PARAMS)
                body["model"] = model_name
                body["messages"] = [{"role": "user", "content": "hi"}]
                raw = json.dumps(body, sort_keys=True).encode()
                async with ClientSession() as c:
                    async with c.post(
                            f"http://127.0.0.1:{rsrv.port}/v1/chat/completions",
                            data=raw,
                            headers={"x-session-id": "S-params",
                                     "content-type": "application/json"}) as r:
                        return r.status, raw, seen.get("body")
            finally:
                await router_app["client"].close()
                await rsrv.close()
                await backend.close()

        return asyncio.run(run())

    def test_params_byte_identical_old_name(self):
        status, sent, got = self._echo_roundtrip("wonderful/gemma-ttfs")
        self.assertEqual(status, 200)
        self.assertEqual(sent, got)

    def test_params_byte_identical_new_name(self):
        status, sent, got = self._echo_roundtrip("wonderful/gemma-4-31b-it")
        self.assertEqual(status, 200)
        self.assertEqual(sent, got)
        for key in ("top_p", "top_k", "temperature", "chat_template_kwargs",
                    "tools", "tool_choice"):
            self.assertIn(key.encode(), got)


if __name__ == "__main__":
    unittest.main(verbosity=2)
