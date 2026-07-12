#!/usr/bin/env python3
"""Unit tests for the client-side Datadog voice instrumentation.

Pure/local: no ddtrace, no Datadog agent. Verifies the TTFS/TTFT math matches
the serving harness, cache-hit percentage, tool latency, and that the whole
thing degrades to a no-op (and never raises) when Datadog is absent.

Run:  python -m unittest test_dd_instrumentation -v
"""
import importlib.util
import os
import unittest

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "dd_instrumentation", os.path.join(_HERE, "dd_instrumentation.py"))
ddi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ddi)


class Clock:
    """Deterministic monotonic clock; advance() moves virtual time (seconds)."""

    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt
        return self.t


def chunk(content=None, usage=None):
    """OpenAI-style streaming chunk as nested dicts."""
    c = {"choices": [{"delta": {"content": content} if content is not None else {}}]}
    if usage is not None:
        c["usage"] = usage
    return c


class TestTTFSMath(unittest.TestCase):
    def test_ttft_is_first_token(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.05)
        rec.observe_delta("Hi", now=clk())
        self.assertAlmostEqual(rec.metrics_ms()["ttft_ms"], 50.0, places=3)

    def test_ttfs_on_char_threshold(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        # 4 deltas of 10 chars: crosses 24 chars on the 3rd (30 >= 24).
        for i in range(4):
            clk.advance(0.02)
            rec.observe_delta("0123456789", now=clk())
        # ttft at 20ms (first), ttfs when cumulative >=24 -> 3rd delta @60ms
        self.assertAlmostEqual(rec.metrics_ms()["ttft_ms"], 20.0, places=3)
        self.assertAlmostEqual(rec.metrics_ms()["ttfs_ms"], 60.0, places=3)

    def test_ttfs_on_sentence_boundary_before_threshold(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.03)
        rec.observe_delta("Hi.", now=clk())   # boundary '.' before 24 chars
        m = rec.metrics_ms()
        self.assertAlmostEqual(m["ttfs_ms"], 30.0, places=3)
        self.assertAlmostEqual(m["ttft_ms"], 30.0, places=3)

    def test_ttfs_hebrew_sof_pasuq_boundary(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.04)
        rec.observe_delta("שלום׃", now=clk())
        self.assertAlmostEqual(rec.metrics_ms()["ttfs_ms"], 40.0, places=3)

    def test_empty_deltas_do_not_set_ttft(self):
        rec = ddi.CompletionRecorder(clock=Clock())
        rec.observe_delta(None)
        rec.observe_delta("")
        self.assertIsNone(rec.metrics_ms()["ttft_ms"])
        self.assertIsNone(rec.metrics_ms()["ttfs_ms"])


class TestCacheAndTool(unittest.TestCase):
    def test_cache_hit_pct(self):
        rec = ddi.CompletionRecorder(clock=Clock())
        rec.record_usage({"prompt_tokens": 1000,
                          "prompt_tokens_details": {"cached_tokens": 920}})
        self.assertAlmostEqual(rec.cache_hit_pct, 92.0)
        self.assertAlmostEqual(rec.metrics_ms()["cache_hit_pct"], 92.0)

    def test_cache_hit_pct_none_without_usage(self):
        rec = ddi.CompletionRecorder(clock=Clock())
        self.assertIsNone(rec.cache_hit_pct)
        self.assertIsNone(rec.metrics_ms()["cache_hit_pct"])

    def test_tool_latency(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.10)
        rec.mark_tool_call_start(now=clk())
        clk.advance(0.25)
        rec.mark_tool_call_complete(now=clk())
        self.assertAlmostEqual(rec.metrics_ms()["tool_latency_ms"], 250.0, places=3)

    def test_total_latency_on_finalize(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.5)
        rec.observe_delta("hello world done", now=clk())
        clk.advance(0.3)
        rec.finalize(now=clk())
        self.assertAlmostEqual(rec.metrics_ms()["total_latency_ms"], 800.0, places=3)


class TestOpenAIChunkExtraction(unittest.TestCase):
    def test_observe_openai_chunk_dict(self):
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.02)
        rec.observe_openai_chunk(chunk("Hello there friend."), now=clk())
        rec.observe_openai_chunk(chunk(usage={"prompt_tokens": 100,
                                              "completion_tokens": 5,
                                              "prompt_tokens_details": {"cached_tokens": 90}}))
        m = rec.metrics_ms()
        self.assertIsNotNone(m["ttfs_ms"])
        self.assertEqual(m["cache_hit_pct"], 90.0)
        self.assertEqual(m["completion_tokens"], 5)

    def test_observe_openai_chunk_object(self):
        class D:
            def __init__(self, **kw):
                self.__dict__.update(kw)
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        ch = D(choices=[D(delta=D(content="Hi."))])
        clk.advance(0.01)
        rec.observe_openai_chunk(ch, now=clk())
        self.assertAlmostEqual(rec.metrics_ms()["ttfs_ms"], 10.0, places=3)


class TestNoOpDegradation(unittest.TestCase):
    def test_instrumentor_noop_when_no_backends(self):
        instr = ddi.VoiceAgentInstrumentor(service="t", tracer=None, statsd=None)
        self.assertFalse(instr.enabled)
        with instr.trace_completion(session_id="s", model="m") as rec:
            rec.observe_openai_chunk(chunk("A speakable sentence here."))
            rec.observe_openai_chunk(chunk(usage={"prompt_tokens": 10,
                                                  "prompt_tokens_details": {"cached_tokens": 9}}))
        # No raise; metrics still computed.
        self.assertIsNotNone(rec.metrics_ms()["ttfs_ms"])
        self.assertEqual(rec.metrics_ms()["cache_hit_pct"], 90.0)

    def test_disable_env_forces_noop(self):
        os.environ["GEMMA_VOICE_DD_DISABLE"] = "1"
        try:
            instr = ddi.VoiceAgentInstrumentor(service="t")
            self.assertFalse(instr.enabled)
        finally:
            del os.environ["GEMMA_VOICE_DD_DISABLE"]

    def test_emit_returns_metrics_and_never_raises(self):
        instr = ddi.VoiceAgentInstrumentor(service="t", tracer=None, statsd=None)
        rec = ddi.CompletionRecorder(clock=Clock())
        rec.observe_delta("done.")
        m = instr.emit(rec, model="m")
        self.assertIn("ttfs_ms", m)

    def test_statsd_emission_when_present(self):
        class FakeStatsd:
            def __init__(self):
                self.calls = []

            def distribution(self, name, val, tags=None):
                self.calls.append(("dist", name, val, tuple(tags or ())))

            def gauge(self, name, val, tags=None):
                self.calls.append(("gauge", name, val, tuple(tags or ())))

        fake = FakeStatsd()
        instr = ddi.VoiceAgentInstrumentor(service="gemma-voice-agent",
                                           env="prod", tracer=None, statsd=fake)
        self.assertTrue(instr.enabled)
        clk = Clock()
        rec = ddi.CompletionRecorder(clock=clk)
        clk.advance(0.05)
        rec.observe_delta("A full speakable sentence.", now=clk())
        rec.record_usage({"prompt_tokens": 100,
                          "prompt_tokens_details": {"cached_tokens": 95}})
        clk.advance(0.2)
        rec.finalize(now=clk())
        instr.emit(rec, model="gemma")
        names = {c[1] for c in fake.calls}
        self.assertIn("gemma.voice.ttfs_ms", names)
        self.assertIn("gemma.voice.cache_hit_pct", names)
        # tags carry service/env/model
        dist_tags = next(c[3] for c in fake.calls if c[1] == "gemma.voice.ttfs_ms")
        self.assertIn("service:gemma-voice-agent", dist_tags)
        self.assertIn("env:prod", dist_tags)
        self.assertIn("model:gemma", dist_tags)


class TestInstrumentStream(unittest.TestCase):
    def test_instrument_stream_yields_all_chunks(self):
        instr = ddi.VoiceAgentInstrumentor(service="t", tracer=None, statsd=None)
        chunks = [chunk("Hello "), chunk("world. "),
                  chunk(usage={"prompt_tokens": 50,
                               "prompt_tokens_details": {"cached_tokens": 40}})]
        out = list(ddi.instrument_stream(instr, iter(chunks), session_id="s", model="m"))
        self.assertEqual(len(out), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
