# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for size-gated prefill coalescing (c20-levers, opt/c20-schedule).

Covers the three review findings:
  P1-1: cold-prefill exemption must be decided from the ORIGINAL prefill size
        and persisted — a large prefill's tail chunk is never deferred.
  P2-3: the per-engine coalescing step counter resets on idle in BOTH
        step() and step_with_batch_queue().
Plus the basic defer/admit behavior for small suffix prefills.
"""

from collections import deque
from types import SimpleNamespace

from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.engine.core import EngineCore
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

COALESCE_CAP = 256


def _output_for(scheduler: Scheduler) -> ModelRunnerOutput:
    """Model output for the running batch: sample a token only for requests
    whose prompt is fully computed (decodes), not for partial prefill chunks."""
    sampled = []
    for req in scheduler.running:
        done_prefill = req.num_computed_tokens >= req.num_prompt_tokens
        sampled.append([1000] if done_prefill else [])
    return ModelRunnerOutput(
        req_ids=[req.request_id for req in scheduler.running],
        req_id_to_index={
            req.request_id: i for i, req in enumerate(scheduler.running)
        },
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def _scheduler_with_running_decode(**kwargs) -> Scheduler:
    """Scheduler with the coalescing cap set and one running decode request
    (defer_prefills requires a non-prefill-chunk running request)."""
    scheduler = create_scheduler(**kwargs)
    scheduler.scheduler_config.prefill_coalesce_max_tokens = COALESCE_CAP
    decode_req = create_requests(1, num_tokens=10, req_ids=["decode-0"])[0]
    scheduler.add_request(decode_req)
    out = scheduler.schedule()
    assert "decode-0" in out.num_scheduled_tokens
    scheduler.update_from_output(out, _output_for(scheduler))
    return scheduler


def test_small_prefill_deferred_then_admitted():
    """A small (<=cap) suffix prefill defers on a throttled step and is
    admitted on the next cadence-aligned step."""
    scheduler = _scheduler_with_running_decode()
    small = create_requests(1, num_tokens=55, req_ids=["small-0"])[0]
    scheduler.add_request(small)

    out = scheduler.schedule(throttle_prefills=True)
    assert "small-0" not in out.num_scheduled_tokens
    assert small.coalesceable_prefill is True
    scheduler.update_from_output(out, _output_for(scheduler))

    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens.get("small-0") == 55


def test_large_prefill_admitted_on_throttled_step():
    """A large (>cap) prefill is exempt from coalescing at admission."""
    scheduler = _scheduler_with_running_decode()
    large = create_requests(1, num_tokens=1000, req_ids=["large-0"])[0]
    scheduler.add_request(large)

    out = scheduler.schedule(throttle_prefills=True)
    assert out.num_scheduled_tokens.get("large-0", 0) > 0
    assert large.coalesceable_prefill is False


def test_large_prefill_tail_chunk_never_deferred():
    """P1-1 regression: as a large prefill is chunked down, its remaining
    tokens eventually drop under the cap — the tail chunk must STILL be
    scheduled on throttled steps (admission-time decision persists)."""
    scheduler = _scheduler_with_running_decode(
        max_num_batched_tokens=128, max_model_len=2048
    )
    large = create_requests(
        1, num_tokens=1000, req_ids=["large-1"], block_size=16
    )[0]
    scheduler.add_request(large)

    # Every step is throttled; the large prefill must make progress on all of
    # them, including the final (<=cap remaining) tail chunk.
    steps = 0
    while large.num_computed_tokens < large.num_prompt_tokens:
        out = scheduler.schedule(throttle_prefills=True)
        assert out.num_scheduled_tokens.get("large-1", 0) > 0, (
            f"large prefill stalled at step {steps} with "
            f"{large.num_prompt_tokens - large.num_computed_tokens} remaining"
        )
        assert large.coalesceable_prefill is False
        scheduler.update_from_output(out, _output_for(scheduler))
        steps += 1
        assert steps < 50, "runaway loop"
    # It really was chunked (i.e. the tail-chunk case was exercised).
    assert steps > 1


def _engine_stub(interval: int = 2, counter: int = 7) -> EngineCore:
    eng = object.__new__(EngineCore)
    eng.prefill_schedule_interval = interval
    eng._prefill_step_counter = counter
    eng.scheduler = SimpleNamespace(has_requests=lambda: False)
    return eng


def test_step_idle_resets_counter():
    eng = _engine_stub()
    outputs, executed = eng.step()
    assert outputs == {} and executed is False
    assert eng._prefill_step_counter == 0


def test_step_with_batch_queue_idle_resets_counter():
    """P2-3 regression: the batch-queue path must mirror step()'s idle reset."""
    eng = _engine_stub()
    eng.batch_queue = deque()
    eng.batch_queue_size = 2
    outputs, executed = eng.step_with_batch_queue()
    assert outputs is None and executed is False
    assert eng._prefill_step_counter == 0


def test_should_throttle_prefills_cadence():
    eng = _engine_stub(interval=2)
    got = []
    for i in range(4):
        eng._prefill_step_counter = i
        got.append(eng._should_throttle_prefills())
    assert got == [False, True, False, True]
    # interval=1 (stock) never throttles.
    eng.prefill_schedule_interval = 1
    eng._prefill_step_counter = 3
    assert eng._should_throttle_prefills() is False


def test_small_prefill_classified_on_normal_step_then_coalesced():
    """Classification-gap regression: a small prefill first admitted on a
    NORMAL (non-throttled) step must still be classified (from its original
    uncached size) so its later in-flight chunks coalesce on throttled steps."""
    scheduler = _scheduler_with_running_decode(
        max_num_batched_tokens=128, max_model_len=2048
    )
    small = create_requests(1, num_tokens=200, req_ids=["small-1"])[0]
    scheduler.add_request(small)

    # First scheduling attempt on a NORMAL step: chunk 1 is scheduled AND the
    # request is classified coalesceable (200 <= cap 256).
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens.get("small-1", 0) > 0
    assert small.coalesceable_prefill is True
    assert small.num_computed_tokens < small.num_prompt_tokens, "must be chunked"
    scheduler.update_from_output(out, _output_for(scheduler))

    # Later THROTTLED step: the in-flight chunk defers (decode still runs).
    out = scheduler.schedule(throttle_prefills=True)
    assert "small-1" not in out.num_scheduled_tokens
    scheduler.update_from_output(out, _output_for(scheduler))

    # Cadence-aligned step: the remaining chunk is admitted.
    out = scheduler.schedule(throttle_prefills=False)
    assert out.num_scheduled_tokens.get("small-1", 0) > 0
