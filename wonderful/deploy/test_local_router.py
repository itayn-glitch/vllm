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
        g = router.PrewarmGate()
        self.assertEqual(g.state, "pending")
        self.assertFalse(g.ready)

    def test_running_not_ready(self):
        g = router.PrewarmGate()
        g.mark_running()
        self.assertEqual(g.state, "running")
        self.assertFalse(g.ready)
        self.assertIsNotNone(g.started_at)

    def test_done_is_ready(self):
        g = router.PrewarmGate()
        g.mark_running()
        g.mark_done()
        self.assertTrue(g.ready)
        self.assertEqual(g.state, "done")

    def test_valve_states_are_ready(self):
        for setter, state in (
            (lambda g: g.mark_skipped("no file"), "skipped"),
            (lambda g: g.mark_failed("boom"), "failed"),
            (lambda g: g.mark_timeout(), "timeout"),
        ):
            g = router.PrewarmGate()
            setter(g)
            self.assertTrue(g.ready, f"{state} must be ready (safety valve)")
            self.assertEqual(g.state, state)

    def test_snapshot_shape(self):
        g = router.PrewarmGate()
        snap = g.snapshot()
        for k in ("state", "ready", "detail", "warmup_file", "timeout_s", "elapsed_s"):
            self.assertIn(k, snap)

    def test_prewarm_skips_when_file_unset(self):
        router.WARMUP_PROMPT_FILE = ""
        router.prewarm = router.PrewarmGate()
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "skipped")
        self.assertTrue(router.prewarm.ready)

    def test_prewarm_skips_when_file_missing(self):
        router.WARMUP_PROMPT_FILE = "/no/such/warmup/file.txt"
        router.prewarm = router.PrewarmGate()
        asyncio.run(router._prewarm({"client": None}))
        self.assertEqual(router.prewarm.state, "skipped")
        self.assertTrue(router.prewarm.ready)

    def test_prewarm_timeout_valve(self):
        # A warmup that never returns must trip the timeout valve -> ready anyway.
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("shared prefix text")
            path = f.name
        self.addCleanup(os.unlink, path)
        router.WARMUP_PROMPT_FILE = path
        router.PREWARM_TIMEOUT_S = 0.2
        router.prewarm = router.PrewarmGate()

        async def _ok_health(client, idx, b):
            return True

        async def _hang(client, idx, b, prompt):
            await asyncio.sleep(30)   # far longer than PREWARM_TIMEOUT_S

        orig_wait, orig_warm = router._wait_healthy, router._warm_one
        router._wait_healthy, router._warm_one = _ok_health, _hang
        try:
            asyncio.run(router._prewarm({"client": None}))
        finally:
            router._wait_healthy, router._warm_one = orig_wait, orig_warm
        self.assertEqual(router.prewarm.state, "timeout")
        self.assertTrue(router.prewarm.ready)

    def test_prewarm_success_marks_done(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("shared prefix text")
            path = f.name
        self.addCleanup(os.unlink, path)
        router.WARMUP_PROMPT_FILE = path
        router.PREWARM_TIMEOUT_S = 5
        router.prewarm = router.PrewarmGate()

        async def _ok_health(client, idx, b):
            return True

        async def _warm(client, idx, b, prompt):
            return None

        orig_wait, orig_warm = router._wait_healthy, router._warm_one
        router._wait_healthy, router._warm_one = _ok_health, _warm
        try:
            asyncio.run(router._prewarm({"client": None}))
        finally:
            router._wait_healthy, router._warm_one = orig_wait, orig_warm
        self.assertEqual(router.prewarm.state, "done")
        self.assertTrue(router.prewarm.ready)

    def test_prewarm_failed_when_backends_never_healthy(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
            f.write("prefix")
            path = f.name
        self.addCleanup(os.unlink, path)
        router.WARMUP_PROMPT_FILE = path
        router.prewarm = router.PrewarmGate()

        async def _bad_health(client, idx, b):
            return False

        orig_wait = router._wait_healthy
        router._wait_healthy = _bad_health
        try:
            asyncio.run(router._prewarm({"client": None}))
        finally:
            router._wait_healthy = orig_wait
        self.assertEqual(router.prewarm.state, "failed")
        self.assertTrue(router.prewarm.ready)


if __name__ == "__main__":
    unittest.main(verbosity=2)
