#!/usr/bin/env python3
"""Client-side Datadog instrumentation for the Gemma voice-agent LLM calls.

Wraps an OpenAI-compatible *streaming* chat completion and records the voice
latency signals the serving team cares about:

  * TTFT  -- time to first streamed token (any content delta).
  * TTFS  -- time to first *speakable* chunk. Matches the serving harness
             exactly: the earliest of (>=24 chars of content accumulated) OR
             (a sentence/clause boundary char appears). This is the number the
             voice agent actually waits on before it can start speaking.
  * tool completion latency -- wall time from the call start to the moment the
             agent's tool round-trip finishes (caller marks start/complete).
  * total latency -- wall time until the stream is exhausted.
  * cache-hit percentage -- usage.prompt_tokens_details.cached_tokens /
             prompt_tokens, i.e. how much of the prompt was served from the
             prefix cache (prewarm health, seen from the client).

Design goals:
  * Degrades to a NO-OP when ddtrace / the Datadog agent are absent. The metric
    math still runs (so callers can log/inspect it) but nothing is emitted and
    nothing is imported at module load beyond the optional guarded imports.
  * Zero hard dependency: `import dd_instrumentation` works with only the
    stdlib. `ddtrace` and `datadog` (dogstatsd) are imported lazily and behind
    try/except.
  * Pure, unit-testable core: `CompletionRecorder` has no I/O.

Typical use around an OpenAI-compatible client::

    instr = VoiceAgentInstrumentor(service="gemma-voice-agent", env="prod")
    with instr.trace_completion(session_id=sess, model=model) as rec:
        stream = client.chat.completions.create(..., stream=True,
                                                stream_options={"include_usage": True})
        for chunk in stream:
            rec.observe_openai_chunk(chunk)
            # ... forward the delta to TTS ...
    # span + gemma.voice.* metrics emitted here (or no-op if DD absent)

Metric names emitted (tags: service, env, session_id? no -- high card; model):
  gemma.voice.ttft_ms          (distribution)
  gemma.voice.ttfs_ms          (distribution)
  gemma.voice.tool_latency_ms  (distribution)
  gemma.voice.total_latency_ms (distribution)
  gemma.voice.cache_hit_pct    (gauge/distribution)
"""
from __future__ import annotations

import os
import re
import time
from contextlib import contextmanager
from typing import Optional

# Match the serving harness (stress_llm_endpoint_v51.py): first-speakable =
# 24 chars OR a sentence/clause boundary (incl. Hebrew sof-pasuq).
TTFS_CHAR_THRESHOLD = 24
_BOUNDARY_RE = re.compile(r"[.!?…:\n׃]")

METRIC_PREFIX = "gemma.voice"


def _truthy(v: Optional[str]) -> bool:
    return (v or "").strip().lower() in ("1", "true", "yes", "on")


# ---- optional Datadog backends (guarded; never hard-fail on absence) --------

def _load_tracer():
    """Return the ddtrace tracer or None if ddtrace is unavailable/disabled."""
    if _truthy(os.getenv("GEMMA_VOICE_DD_DISABLE")):
        return None
    try:
        from ddtrace import tracer  # type: ignore
        return tracer
    except Exception:  # noqa: BLE001  (ImportError or partial install)
        return None


def _load_statsd():
    """Return a dogstatsd client or None if unavailable/disabled."""
    if _truthy(os.getenv("GEMMA_VOICE_DD_DISABLE")):
        return None
    try:
        from datadog.dogstatsd import DogStatsd  # type: ignore
        host = os.getenv("DD_AGENT_HOST", "localhost")
        port = int(os.getenv("DD_DOGSTATSD_PORT", "8125"))
        return DogStatsd(host=host, port=port)
    except Exception:  # noqa: BLE001
        return None


class CompletionRecorder:
    """Pure, I/O-free accumulator of one streamed completion's latency signals.

    ``now`` defaults to ``time.perf_counter`` but is injectable for tests.
    """

    def __init__(self, clock=time.perf_counter):
        self._clock = clock
        self._t0 = clock()
        self._content = []            # streamed content pieces
        self._chars = 0
        self.ttft_s: Optional[float] = None
        self.ttfs_s: Optional[float] = None
        self.total_s: Optional[float] = None
        self._tool_start_s: Optional[float] = None
        self.tool_latency_s: Optional[float] = None
        self.prompt_tokens: Optional[int] = None
        self.cached_tokens: Optional[int] = None
        self.completion_tokens: Optional[int] = None
        self.finalized = False

    # ---- streaming ----
    def observe_delta(self, text: Optional[str], now: Optional[float] = None) -> None:
        """Record one content delta (may be empty for role/tool-only chunks)."""
        if not text:
            return
        t = self._clock() if now is None else now
        if self.ttft_s is None:
            self.ttft_s = t - self._t0
        self._content.append(text)
        self._chars += len(text)
        if self.ttfs_s is None and (
            self._chars >= TTFS_CHAR_THRESHOLD or _BOUNDARY_RE.search(text)
        ):
            self.ttfs_s = t - self._t0

    def observe_openai_chunk(self, chunk, now: Optional[float] = None) -> None:
        """Extract content + usage from an OpenAI streaming chunk (obj or dict)."""
        text = _chunk_delta_content(chunk)
        self.observe_delta(text, now=now)
        usage = _chunk_usage(chunk)
        if usage:
            self.record_usage(usage)

    # ---- tool round-trip ----
    def mark_tool_call_start(self, now: Optional[float] = None) -> None:
        if self._tool_start_s is None:
            self._tool_start_s = (self._clock() if now is None else now) - self._t0

    def mark_tool_call_complete(self, now: Optional[float] = None) -> None:
        end = (self._clock() if now is None else now) - self._t0
        start = self._tool_start_s if self._tool_start_s is not None else 0.0
        self.tool_latency_s = max(0.0, end - start)

    # ---- usage ----
    def record_usage(self, usage) -> None:
        pt = _get(usage, "prompt_tokens")
        ct = _get(usage, "completion_tokens")
        details = _get(usage, "prompt_tokens_details") or {}
        cached = _get(details, "cached_tokens")
        if isinstance(pt, (int, float)):
            self.prompt_tokens = int(pt)
        if isinstance(ct, (int, float)):
            self.completion_tokens = int(ct)
        if isinstance(cached, (int, float)):
            self.cached_tokens = int(cached)

    # ---- finalize ----
    def finalize(self, now: Optional[float] = None) -> None:
        if not self.finalized:
            self.total_s = (self._clock() if now is None else now) - self._t0
            self.finalized = True

    @property
    def cache_hit_pct(self) -> Optional[float]:
        if self.prompt_tokens and self.cached_tokens is not None and self.prompt_tokens > 0:
            return 100.0 * self.cached_tokens / self.prompt_tokens
        return None

    def metrics_ms(self) -> dict:
        """Latency signals in milliseconds + cache-hit pct; None where unknown."""
        def ms(s):
            return None if s is None else round(s * 1000.0, 3)
        return {
            "ttft_ms": ms(self.ttft_s),
            "ttfs_ms": ms(self.ttfs_s),
            "tool_latency_ms": ms(self.tool_latency_s),
            "total_latency_ms": ms(self.total_s),
            "cache_hit_pct": (None if self.cache_hit_pct is None
                              else round(self.cache_hit_pct, 3)),
            "prompt_tokens": self.prompt_tokens,
            "cached_tokens": self.cached_tokens,
            "completion_tokens": self.completion_tokens,
        }


# ---- chunk extraction helpers (support OpenAI SDK objects AND dicts) --------

def _get(obj, key, default=None):
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _chunk_delta_content(chunk):
    choices = _get(chunk, "choices")
    if not choices:
        return None
    first = choices[0]
    delta = _get(first, "delta")
    return _get(delta, "content")


def _chunk_usage(chunk):
    return _get(chunk, "usage")


class VoiceAgentInstrumentor:
    """Wraps completions in a Datadog span + emits gemma.voice.* metrics.

    No-op-safe: if ddtrace/dogstatsd are unavailable (or GEMMA_VOICE_DD_DISABLE
    is set) it still runs the metric math and yields a recorder, but emits
    nothing. ``enabled`` reflects whether any Datadog backend was found.
    """

    def __init__(self, service: str = "gemma-voice-agent",
                 env: Optional[str] = None, tracer=None, statsd=None,
                 default_tags: Optional[dict] = None):
        self.service = service
        self.env = env or os.getenv("DD_ENV") or os.getenv("GEMMA_VOICE_ENV")
        self._tracer = tracer if tracer is not None else _load_tracer()
        self._statsd = statsd if statsd is not None else _load_statsd()
        self._default_tags = dict(default_tags or {})

    @property
    def enabled(self) -> bool:
        return self._tracer is not None or self._statsd is not None

    def _tags(self, model, extra=None):
        tags = {"service": self.service}
        if self.env:
            tags["env"] = self.env
        if model:
            tags["model"] = str(model)
        tags.update(self._default_tags)
        if extra:
            tags.update(extra)
        return tags

    def emit(self, rec: CompletionRecorder, model=None, extra_tags=None) -> dict:
        """Emit metrics for a (finalized) recorder; returns the metrics dict."""
        rec.finalize()
        m = rec.metrics_ms()
        if self._statsd is not None:
            tag_list = [f"{k}:{v}" for k, v in self._tags(model, extra_tags).items()]
            try:
                for name, val in (
                    ("ttft_ms", m["ttft_ms"]),
                    ("ttfs_ms", m["ttfs_ms"]),
                    ("tool_latency_ms", m["tool_latency_ms"]),
                    ("total_latency_ms", m["total_latency_ms"]),
                ):
                    if val is not None:
                        self._statsd.distribution(f"{METRIC_PREFIX}.{name}", val, tags=tag_list)
                if m["cache_hit_pct"] is not None:
                    self._statsd.gauge(f"{METRIC_PREFIX}.cache_hit_pct",
                                       m["cache_hit_pct"], tags=tag_list)
            except Exception:  # noqa: BLE001  (never break the call path)
                pass
        return m

    @contextmanager
    def trace_completion(self, session_id: Optional[str] = None, model=None,
                         extra_tags: Optional[dict] = None):
        """Context manager yielding a CompletionRecorder.

        On exit: finalizes the recorder, tags a ddtrace span (if available) with
        the latency signals, and emits gemma.voice.* metrics. All emission is
        best-effort and never raises into the caller's code path.
        """
        rec = CompletionRecorder()
        span_cm = None
        span = None
        if self._tracer is not None:
            try:
                span_cm = self._tracer.trace(f"{METRIC_PREFIX}.completion",
                                             service=self.service,
                                             resource=str(model or "chat.completions"))
                span = span_cm.__enter__()
            except Exception:  # noqa: BLE001
                span_cm = span = None
        try:
            yield rec
        finally:
            m = self.emit(rec, model=model, extra_tags=extra_tags)
            if span is not None:
                try:
                    for k, v in self._tags(model, extra_tags).items():
                        span.set_tag(k, v)
                    if session_id:
                        span.set_tag("session_id", session_id)
                    for k, v in m.items():
                        if v is not None:
                            span.set_metric(k, v)
                except Exception:  # noqa: BLE001
                    pass
            if span_cm is not None:
                try:
                    span_cm.__exit__(None, None, None)
                except Exception:  # noqa: BLE001
                    pass


def instrument_stream(instr: VoiceAgentInstrumentor, stream, session_id=None,
                      model=None, extra_tags=None):
    """Generator that yields chunks from ``stream`` while recording metrics.

    Convenience wrapper for the common loop. Emits on exhaustion::

        for chunk in instrument_stream(instr, client_stream, session_id=s):
            forward_to_tts(chunk)
    """
    with instr.trace_completion(session_id=session_id, model=model,
                                extra_tags=extra_tags) as rec:
        for chunk in stream:
            rec.observe_openai_chunk(chunk)
            yield chunk
