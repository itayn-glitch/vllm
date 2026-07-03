# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest

from vllm.v1.core.sched.output import (
    CachedRequestData,
    SchedulerOutput,
    WonderfulExecMode,
)
from vllm.v1.outputs import ModelRunnerOutput

from .utils import create_requests, create_scheduler

pytestmark = pytest.mark.cpu_test


def _model_output(output: SchedulerOutput, sampled: list[list[int]]) -> ModelRunnerOutput:
    req_ids = list(output.num_scheduled_tokens)
    return ModelRunnerOutput(
        req_ids=req_ids,
        req_id_to_index={req_id: i for i, req_id in enumerate(req_ids)},
        sampled_token_ids=sampled,
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


def test_wonderful_sprint_request_clears_stale_spec_state_before_schedule():
    scheduler = create_scheduler(num_speculative_tokens=4)
    scheduler.wonderful_two_pool_sprint_tokens = 8
    (request,) = create_requests(num_requests=1, num_tokens=1)

    scheduler.add_request(request)
    output = scheduler.schedule()
    scheduler.update_from_output(output, _model_output(output, [[100]]))

    request.spec_token_ids = [11, 12, 13, 14]

    output = scheduler.schedule()

    assert output.wonderful_exec_modes == {
        request.request_id: WonderfulExecMode.SPRINT,
    }
    assert output.num_scheduled_tokens[request.request_id] == 1
    assert request.request_id not in output.scheduled_spec_decode_tokens
    assert request.spec_token_ids == []


def test_wonderful_mixed_async_batch_keeps_sprint_placeholders_vanilla():
    scheduler = create_scheduler(async_scheduling=True)
    sprint_request, spec_request = create_requests(num_requests=2, num_tokens=1)
    scheduler.requests = {
        sprint_request.request_id: sprint_request,
        spec_request.request_id: spec_request,
    }

    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=scheduler._make_cached_request_data(
            running_reqs=[],
            resumed_reqs=[],
            num_scheduled_tokens={},
            spec_decode_tokens={},
            req_to_new_blocks={},
        ),
        num_scheduled_tokens={
            sprint_request.request_id: 1,
            spec_request.request_id: 5,
        },
        total_num_scheduled_tokens=6,
        scheduled_spec_decode_tokens={spec_request.request_id: [1, 2, 3, 4]},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        num_spec_tokens_to_schedule=4,
        wonderful_exec_modes={
            sprint_request.request_id: WonderfulExecMode.SPRINT,
            spec_request.request_id: WonderfulExecMode.SPEC,
        },
    )

    scheduler._update_after_schedule(output)

    assert sprint_request.num_output_placeholders == 1
    assert sprint_request.spec_token_ids == []
    assert spec_request.num_output_placeholders == 5
    assert spec_request.spec_token_ids == [-1, -1, -1, -1]


def test_wonderful_two_pool_split_filters_scheduler_output():
    scheduler = create_scheduler(async_scheduling=True)
    sprint_request, spec_request = create_requests(num_requests=2, num_tokens=1)
    cached_reqs = CachedRequestData(
        req_ids=[sprint_request.request_id, spec_request.request_id],
        resumed_req_ids=set(),
        new_token_ids=[[], []],
        all_token_ids={},
        new_block_ids=[None, None],
        num_computed_tokens=[0, 0],
        num_output_tokens=[0, 0],
    )

    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={
            sprint_request.request_id: 1,
            spec_request.request_id: 5,
        },
        total_num_scheduled_tokens=6,
        scheduled_spec_decode_tokens={spec_request.request_id: [1, 2, 3, 4]},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0],
        finished_req_ids={"finished"},
        free_encoder_mm_hashes=["mm"],
        num_spec_tokens_to_schedule=4,
        wonderful_exec_modes={
            sprint_request.request_id: WonderfulExecMode.SPRINT,
            spec_request.request_id: WonderfulExecMode.SPEC,
        },
    )

    split = output.wonderful_two_pool_split()

    assert split is not None
    assert split.sprint.num_scheduled_tokens == {sprint_request.request_id: 1}
    assert split.sprint.total_num_scheduled_tokens == 1
    assert split.sprint.scheduled_spec_decode_tokens == {}
    assert split.sprint.wonderful_sprint_batch
    assert split.sprint.finished_req_ids == {"finished"}
    assert split.sprint.free_encoder_mm_hashes == ["mm"]
    assert split.sprint.wonderful_defer_block_free_advance
    assert split.spec.num_scheduled_tokens == {spec_request.request_id: 5}
    assert split.spec.total_num_scheduled_tokens == 5
    assert split.spec.scheduled_spec_decode_tokens == {
        spec_request.request_id: [1, 2, 3, 4],
    }
    assert split.spec.finished_req_ids == set()
    assert split.spec.free_encoder_mm_hashes == []
    assert not split.spec.wonderful_defer_block_free_advance


def test_wonderful_two_pool_split_preserves_empty_pp_token_deltas():
    sprint_request, spec_request = create_requests(num_requests=2, num_tokens=1)
    cached_reqs = CachedRequestData(
        req_ids=[sprint_request.request_id, spec_request.request_id],
        resumed_req_ids=set(),
        new_token_ids=[],
        all_token_ids={},
        new_block_ids=[None, None],
        num_computed_tokens=[4, 8],
        num_output_tokens=[1, 4],
    )

    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={
            sprint_request.request_id: 1,
            spec_request.request_id: 5,
        },
        total_num_scheduled_tokens=6,
        scheduled_spec_decode_tokens={spec_request.request_id: [1, 2, 3, 4]},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        wonderful_exec_modes={
            sprint_request.request_id: WonderfulExecMode.SPRINT,
            spec_request.request_id: WonderfulExecMode.SPEC,
        },
    )

    split = output.wonderful_two_pool_split()

    assert split is not None
    assert split.sprint.scheduled_cached_reqs.new_token_ids == []
    assert split.spec.scheduled_cached_reqs.new_token_ids == []
    assert split.sprint.scheduled_cached_reqs.num_computed_tokens == [4]
    assert split.spec.scheduled_cached_reqs.num_computed_tokens == [8]


def test_wonderful_two_pool_split_requires_sprint_row():
    scheduler = create_scheduler(async_scheduling=True)
    prefill_request, spec_request = create_requests(num_requests=2, num_tokens=1)
    cached_reqs = CachedRequestData(
        req_ids=[prefill_request.request_id, spec_request.request_id],
        resumed_req_ids=set(),
        new_token_ids=[[], []],
        all_token_ids={},
        new_block_ids=[None, None],
        num_computed_tokens=[0, 0],
        num_output_tokens=[0, 8],
    )

    output = SchedulerOutput(
        scheduled_new_reqs=[],
        scheduled_cached_reqs=cached_reqs,
        num_scheduled_tokens={
            prefill_request.request_id: 1,
            spec_request.request_id: 5,
        },
        total_num_scheduled_tokens=6,
        scheduled_spec_decode_tokens={spec_request.request_id: [1, 2, 3, 4]},
        scheduled_encoder_inputs={},
        num_common_prefix_blocks=[0],
        finished_req_ids=set(),
        free_encoder_mm_hashes=[],
        wonderful_exec_modes={
            prefill_request.request_id: WonderfulExecMode.PREFILL,
            spec_request.request_id: WonderfulExecMode.SPEC,
        },
    )

    assert output.wonderful_two_pool_split() is None
