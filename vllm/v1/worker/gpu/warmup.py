# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import os
from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import Any

import numpy as np
import torch

from vllm import PoolingParams, SamplingParams
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv
from vllm.v1.core.sched.output import (
    CachedRequestData,
    GrammarOutput,
    NewRequestData,
    SchedulerOutput,
)
from vllm.v1.kv_cache_interface import MambaSpec
from vllm.v1.request import Request
from vllm.v1.worker.gpu.model_runner import GPUModelRunner

logger = init_logger(__name__)


def _wonderful_warmup_sprint_decode() -> bool:
    return bool(int(os.getenv("VLLM_WONDERFUL_WARMUP_SPRINT_DECODE", "0")))


def _wonderful_warmup_sprint_decode_batch_sizes() -> list[int]:
    raw_sizes = os.getenv("VLLM_WONDERFUL_WARMUP_SPRINT_DECODE_BATCH_SIZES", "")
    return [int(raw_size) for raw_size in raw_sizes.split(",") if raw_size.strip()]


# Default long-prefill warmup length (~11k tokens), matching prod prompt size so
# the first real request never JIT-compiles long-seq prefill kernels.
_WONDERFUL_LONG_WARMUP_DEFAULT_TOKENS = 11264


def _wonderful_long_warmup() -> bool:
    """Master gate for Wonderful long-prefill and MTP warmup passes.

    DEFAULT OFF. Enabled with ``VLLM_WONDERFUL_LONG_WARMUP=1``. When on, warmup
    force-JITs the long (~11k-token) prefill kernels and both greedy and
    production-sampling MTP draft/verify decode kernels (q=1 and
    q=decode_query_len) across the CUDA graph capture buckets, so the first
    real request pays zero Triton-JIT.
    """
    return bool(int(os.getenv("VLLM_WONDERFUL_LONG_WARMUP", "0")))


def _wonderful_long_warmup_prefill_tokens() -> int:
    """Prompt length (tokens) for the long-prefill warmup pass."""
    return int(
        os.getenv(
            "VLLM_WONDERFUL_LONG_WARMUP_TOKENS",
            str(_WONDERFUL_LONG_WARMUP_DEFAULT_TOKENS),
        )
    )


def _warmup_group_block_count(num_tokens: int, spec: Any) -> int:
    """Per-request block count for a KV cache group (mirrors the closure in
    ``warmup_kernels``, incl. Mamba align-mode reservation)."""
    num_blocks = cdiv(num_tokens, spec.block_size)
    if isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align":
        num_blocks += spec.num_speculative_blocks
    return num_blocks


def _long_warmup_capture_batch_sizes(model_runner: GPUModelRunner) -> list[int]:
    """Batch sizes (num_reqs) to warm the greedy MTP decode path for.

    Derived from the uniform-decode CUDA graph capture buckets: a captured
    ``num_tokens`` bucket corresponds to ``num_tokens // decode_query_len``
    requests. Always includes 1 and ``max_num_reqs`` so both the small-batch
    (c1) and full-batch (c8) verify shapes are covered before serving.
    """
    decode_query_len = max(1, model_runner.decode_query_len)
    max_num_reqs = model_runner.max_num_reqs
    capture_sizes = model_runner.compilation_config.cudagraph_capture_sizes or []

    batch_sizes: set[int] = {1, max_num_reqs}
    for size in capture_sizes:
        if size % decode_query_len == 0:
            num_reqs = size // decode_query_len
            if 1 <= num_reqs <= max_num_reqs:
                batch_sizes.add(num_reqs)
    return sorted(b for b in batch_sizes if b >= 1)


def run_long_prefill_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_prompt_tokens: int,
) -> bool:
    """Warm the long-sequence prefill kernels with a single request.

    Runs a ~``num_prompt_tokens``-token prefill for one request, chunked to fit
    ``max_num_batched_tokens`` (exercising the chunked-prefill path exactly as
    prod does). This forces Triton-JIT of the long-seq prefill / sliding-prefill
    specializations and ``reduce_segments`` at realistic segment counts before
    the JIT monitor arms. KV-block availability is guarded; on shortage the
    prompt is capped (or the pass skipped).
    """
    if model_runner.is_pooling_model:
        return False

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)
    kv_cache_specs = [g.kv_cache_spec for g in kv_cache_groups]

    max_batched = model_runner.scheduler_config.max_num_batched_tokens
    num_prompt_tokens = max(3, min(num_prompt_tokens, max_batched * 32))

    # Cap the prompt to the KV blocks actually available (reserve null block 0).
    available_blocks = model_runner.kv_cache_config.num_blocks - 1
    min_block_size = min(s.block_size for s in kv_cache_specs)
    # Upper bound on tokens whose blocks (summed over groups) fit in the cache.
    while num_prompt_tokens >= 3:
        block_counts = [
            _warmup_group_block_count(num_prompt_tokens, s) for s in kv_cache_specs
        ]
        if sum(block_counts) <= available_blocks:
            break
        # Shrink by roughly the overflow, at least one block worth of tokens.
        num_prompt_tokens -= max(min_block_size, min_block_size * num_kv_cache_groups)
    if num_prompt_tokens < 3:
        logger.warning(
            "Skipping Wonderful long-prefill warmup: not enough KV blocks "
            "(%d available).",
            available_blocks,
        )
        return False

    prefill_block_counts = [
        _warmup_group_block_count(num_prompt_tokens, s) for s in kv_cache_specs
    ]

    req_id = "_wonderful_long_prefill_"
    prompt_token_ids = list(range(num_prompt_tokens))
    sampling_params = SamplingParams(max_tokens=2, temperature=0.0)

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        block_ids = list(range(next_block_id, next_block_id + num_blocks))
        next_block_id += num_blocks
        return block_ids

    block_ids = tuple(_alloc_blocks(n) for n in prefill_block_counts)

    chunk_size = min(num_prompt_tokens, max_batched)
    logger.info(
        "Warming Wonderful long-prefill path: %d tokens in chunks of %d.",
        num_prompt_tokens,
        chunk_size,
    )

    # First chunk: schedule the request as new (num_computed_tokens=0). All
    # blocks are pre-allocated so subsequent chunks need no new blocks.
    new_req = NewRequestData(
        req_id=req_id,
        prompt_token_ids=prompt_token_ids,
        mm_features=[],
        sampling_params=sampling_params,
        pooling_params=None,
        block_ids=block_ids,
        num_computed_tokens=0,
        lora_request=None,
        prefill_token_ids=prompt_token_ids,
    )
    first_chunk = min(chunk_size, num_prompt_tokens)
    first_output = SchedulerOutput.make_empty()
    first_output.scheduled_new_reqs = [new_req]
    first_output.num_scheduled_tokens = {req_id: first_chunk}
    first_output.total_num_scheduled_tokens = first_chunk
    first_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
    worker_execute_model(first_output)
    worker_sample_tokens(None)

    computed = first_chunk
    while computed < num_prompt_tokens:
        this_chunk = min(chunk_size, num_prompt_tokens - computed)
        cached = CachedRequestData.make_empty()
        cached.req_ids = [req_id]
        cached.num_computed_tokens = [computed]
        # Still in the prefill (context) phase until the whole prompt is done.
        cached.num_output_tokens = [0]
        cached.new_block_ids = [None]

        chunk_output = SchedulerOutput.make_empty()
        chunk_output.scheduled_cached_reqs = cached
        chunk_output.num_scheduled_tokens = {req_id: this_chunk}
        chunk_output.total_num_scheduled_tokens = this_chunk
        chunk_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
        worker_execute_model(chunk_output)
        worker_sample_tokens(None)
        computed += this_chunk

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {req_id}
    worker_execute_model(cleanup_output)
    return True


def _wonderful_mtp_warmup_params(
    decode_query_len: int,
) -> list[tuple[str, str, SamplingParams]]:
    max_tokens = decode_query_len + 2
    return [
        (
            "greedy",
            "_wonderful_greedy",
            SamplingParams(max_tokens=max_tokens, temperature=0.0),
        ),
        (
            "production sampler",
            "_wonderful_production_sampler",
            SamplingParams(
                max_tokens=max_tokens,
                temperature=1.0,
                seed=0,
                top_k=64,
                top_p=0.95,
                min_p=0.0,
                presence_penalty=0.0,
                frequency_penalty=0.0,
                repetition_penalty=1.0,
            ),
        ),
    ]


def run_mtp_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    batch_sizes: list[int],
    sampling_params: SamplingParams,
    req_id_prefix: str,
    label: str,
) -> bool:
    """Warm MTP draft/verify decode kernels for one sampling contract.

    ``for_sampler_warmup`` uses temperature=0.9, so the greedy fast-path
    (``Sampler.is_greedy_fastpath_eligible`` and the greedy branch of the
    rejection sampler) and the exact production top-k/top-p specialization need
    dedicated coverage. For each capture bucket this prefills ``batch_size``
    requests, then runs a q=decode_query_len spec-decode verify step and a q=1
    decode step.
    """
    if model_runner.is_pooling_model:
        return False

    num_spec_steps = model_runner.num_speculative_steps
    decode_query_len = model_runner.decode_query_len
    prompt_len = decode_query_len + 1
    decode_len = prompt_len + decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)
    kv_cache_specs = [g.kv_cache_spec for g in kv_cache_groups]

    prefill_block_counts = [
        _warmup_group_block_count(prompt_len, s) for s in kv_cache_specs
    ]
    decode_block_counts = [
        _warmup_group_block_count(decode_len, s) for s in kv_cache_specs
    ]
    decode_block_deltas = [
        d - p for d, p in zip(decode_block_counts, prefill_block_counts)
    ]
    q1_block_counts = [
        _warmup_group_block_count(decode_len + 1, s) for s in kv_cache_specs
    ]
    q1_block_deltas = [q - d for q, d in zip(q1_block_counts, decode_block_counts)]
    max_blocks_per_req = sum(q1_block_counts)

    available_blocks = model_runner.kv_cache_config.num_blocks - 1
    max_reqs_by_mem = max(1, available_blocks // max(1, max_blocks_per_req))

    warmed_any = False
    for batch_size in batch_sizes:
        if batch_size > max_reqs_by_mem:
            logger.warning(
                "Skipping Wonderful greedy MTP warmup for batch_size=%d "
                "(only %d fit in KV cache).",
                batch_size,
                max_reqs_by_mem,
            )
            continue

        req_ids = [f"{req_id_prefix}_{batch_size}_{i}_" for i in range(batch_size)]
        next_block_id = 1

        def _alloc_blocks(num_blocks: int) -> list[int]:
            nonlocal next_block_id
            block_ids = list(range(next_block_id, next_block_id + num_blocks))
            next_block_id += num_blocks
            return block_ids

        logger.info(
            "Warming Wonderful %s MTP decode (q=1 and q=%d) for batch_size=%d.",
            label,
            decode_query_len,
            batch_size,
        )

        # Step 1: prefill `batch_size` requests with the selected contract.
        new_reqs = [
            NewRequestData(
                req_id=req_ids[i],
                prompt_token_ids=list(range(prompt_len)),
                mm_features=[],
                sampling_params=sampling_params,
                pooling_params=None,
                block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
                num_computed_tokens=0,
                lora_request=None,
                prefill_token_ids=list(range(prompt_len)),
            )
            for i in range(batch_size)
        ]
        prefill_output = SchedulerOutput.make_empty()
        prefill_output.scheduled_new_reqs = new_reqs
        prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
        prefill_output.total_num_scheduled_tokens = prompt_len * batch_size
        prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
        worker_execute_model(prefill_output)
        worker_sample_tokens(None)

        # Step 2: q=decode_query_len spec-decode verify step.
        verify_new_block = any(decode_block_deltas)
        verify_cached = CachedRequestData.make_empty()
        verify_cached.req_ids = list(req_ids)
        verify_cached.num_computed_tokens = [prompt_len] * batch_size
        verify_cached.num_output_tokens = [1] * batch_size
        verify_cached.new_block_ids = [
            tuple(_alloc_blocks(n) for n in decode_block_deltas)
            if verify_new_block
            else None
            for _ in range(batch_size)
        ]
        verify_output = SchedulerOutput.make_empty()
        verify_output.scheduled_cached_reqs = verify_cached
        verify_output.num_scheduled_tokens = {rid: decode_query_len for rid in req_ids}
        if num_spec_steps > 0:
            verify_output.scheduled_spec_decode_tokens = {
                rid: [0] * num_spec_steps for rid in req_ids
            }
        verify_output.total_num_scheduled_tokens = decode_query_len * batch_size
        verify_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
        worker_execute_model(verify_output)
        worker_sample_tokens(None)

        # Step 3: q=1 decode step (single accepted token).
        q1_new_block = any(q1_block_deltas)
        q1_cached = CachedRequestData.make_empty()
        q1_cached.req_ids = list(req_ids)
        q1_cached.num_computed_tokens = [decode_len] * batch_size
        q1_cached.num_output_tokens = [1 + decode_query_len] * batch_size
        q1_cached.new_block_ids = [
            tuple(_alloc_blocks(n) for n in q1_block_deltas) if q1_new_block else None
            for _ in range(batch_size)
        ]
        q1_output = SchedulerOutput.make_empty()
        q1_output.scheduled_cached_reqs = q1_cached
        q1_output.num_scheduled_tokens = {rid: 1 for rid in req_ids}
        q1_output.total_num_scheduled_tokens = batch_size
        q1_output.num_common_prefix_blocks = [0] * num_kv_cache_groups
        worker_execute_model(q1_output)
        worker_sample_tokens(None)

        # Free this bucket's requests before the next (blocks reused).
        cleanup_output = SchedulerOutput.make_empty()
        cleanup_output.finished_req_ids = set(req_ids)
        worker_execute_model(cleanup_output)
        warmed_any = True

    return warmed_any


def run_mixed_prefill_decode_warmup(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
    num_tokens: int,
    *,
    mixed_step_context: AbstractContextManager[object] | None = None,
    req_id_prefix: str = "_v2_mixed_warmup",
) -> bool:
    """Run a V2 mixed prefill+decode step through normal scheduler inputs."""
    if model_runner.is_pooling_model or model_runner.max_num_reqs < 2 or num_tokens < 3:
        return False

    decode_req_id = f"{req_id_prefix}_decode_"
    prefill_req_id = f"{req_id_prefix}_prefill_"
    decode_prompt_len = 2
    decode_scheduled_tokens = 1
    prefill_len = num_tokens - decode_scheduled_tokens
    decode_token_ids = list(range(decode_prompt_len))
    prefill_token_ids = list(range(prefill_len))

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)
    group_block_sizes = [g.kv_cache_spec.block_size for g in kv_cache_groups]
    decode_prefill_block_counts = [
        cdiv(decode_prompt_len, block_size) for block_size in group_block_sizes
    ]
    decode_block_counts = [
        cdiv(decode_prompt_len + decode_scheduled_tokens, block_size)
        for block_size in group_block_sizes
    ]
    decode_block_deltas = [
        decode - prefill
        for decode, prefill in zip(decode_block_counts, decode_prefill_block_counts)
    ]
    prefill_block_counts = [
        cdiv(prefill_len, block_size) for block_size in group_block_sizes
    ]
    required_blocks = sum(decode_block_counts) + sum(prefill_block_counts)
    if model_runner.kv_cache_config.num_blocks <= required_blocks:
        logger.warning(
            "Skipping V2 mixed prefill+decode warmup because only %d KV blocks "
            "are available for %d required warmup blocks.",
            model_runner.kv_cache_config.num_blocks,
            required_blocks,
        )
        return False

    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        block_ids = list(range(next_block_id, next_block_id + num_blocks))
        next_block_id += num_blocks
        return block_ids

    sampling_params = SamplingParams(max_tokens=2, temperature=0.0)

    decode_prefill_output = SchedulerOutput.make_empty()
    decode_prefill_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=decode_req_id,
            prompt_token_ids=decode_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in decode_prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=decode_token_ids,
        ),
    ]
    decode_prefill_output.num_scheduled_tokens = {
        decode_req_id: decode_prompt_len,
    }
    decode_prefill_output.total_num_scheduled_tokens = decode_prompt_len
    decode_prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    decode_new_blocks = tuple(_alloc_blocks(n) for n in decode_block_deltas)
    cached_decode_req = CachedRequestData.make_empty()
    cached_decode_req.req_ids = [decode_req_id]
    cached_decode_req.num_computed_tokens = [decode_prompt_len]
    cached_decode_req.num_output_tokens = [1]
    cached_decode_req.new_block_ids = [
        decode_new_blocks if any(decode_block_deltas) else None
    ]

    mixed_output = SchedulerOutput.make_empty()
    mixed_output.scheduled_cached_reqs = cached_decode_req
    mixed_output.scheduled_new_reqs = [
        NewRequestData(
            req_id=prefill_req_id,
            prompt_token_ids=prefill_token_ids,
            mm_features=[],
            sampling_params=sampling_params,
            pooling_params=None,
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            num_computed_tokens=0,
            lora_request=None,
            prefill_token_ids=prefill_token_ids,
        ),
    ]
    mixed_output.num_scheduled_tokens = {
        decode_req_id: decode_scheduled_tokens,
        prefill_req_id: prefill_len,
    }
    mixed_output.total_num_scheduled_tokens = num_tokens
    mixed_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = {decode_req_id, prefill_req_id}

    context = mixed_step_context or nullcontext()
    model_runner.kv_connector.set_disabled(True)
    try:
        worker_execute_model(decode_prefill_output)
        worker_sample_tokens(None)
        with context:
            worker_execute_model(mixed_output)
            worker_sample_tokens(None)
        worker_execute_model(cleanup_output)
    finally:
        model_runner.kv_connector.set_disabled(False)
    return True


@torch.inference_mode()
def warmup_kernels(
    model_runner: GPUModelRunner,
    worker_execute_model: Callable[[SchedulerOutput], Any],
    worker_sample_tokens: Callable[[GrammarOutput | None], Any],
) -> None:
    """Run two execute_model + sample_tokens iterations to JIT compile
    triton kernels. We must call the provided worker's execute_model for
    pipeline parallel coordination.

    The first iteration simulates a prefill with requests of
    decode_query_len + 1 prompt tokens each. The second iteration simulates
    a decode step with all requests generating decode_query_len tokens.
    """
    num_spec_steps = model_runner.num_speculative_steps
    decode_query_len = model_runner.decode_query_len
    # Use decode_query_len + 1 tokens so the prefill batch's per-request query
    # length exceeds decode_query_len, preventing it from being misclassified as
    # a uniform decode batch.
    prompt_len = decode_query_len + 1
    prompt_token_ids = list(range(prompt_len))
    # After prefill, decode generates decode_query_len tokens.
    decode_len = prompt_len + decode_query_len

    kv_cache_groups = model_runner.kv_cache_config.kv_cache_groups
    num_kv_cache_groups = len(kv_cache_groups)

    # Compute per-request block counts for each KV cache group.
    def _warmup_block_count(num_tokens: int, spec: Any) -> int:
        num_blocks = cdiv(num_tokens, spec.block_size)
        if isinstance(spec, MambaSpec) and spec.mamba_cache_mode == "align":
            # Align mode reserves extra blocks beyond the token range for the
            # speculative-decode running-state snapshots.
            num_blocks += spec.num_speculative_blocks
        return num_blocks

    kv_cache_specs = [g.kv_cache_spec for g in kv_cache_groups]
    prefill_block_counts = [_warmup_block_count(prompt_len, s) for s in kv_cache_specs]
    decode_block_counts = [_warmup_block_count(decode_len, s) for s in kv_cache_specs]
    decode_block_deltas = [
        d - p for d, p in zip(decode_block_counts, prefill_block_counts)
    ]
    max_blocks_per_req = sum(decode_block_counts)

    num_reqs = min(
        model_runner.scheduler_config.max_num_seqs,
        model_runner.scheduler_config.max_num_batched_tokens
        // max(prompt_len, decode_query_len),
        # Reserve block 0 (null block) and ensure we have enough blocks.
        max(1, (model_runner.kv_cache_config.num_blocks - 1) // max_blocks_per_req),
    )

    req_ids = [f"_warmup_{i}_" for i in range(num_reqs)]

    # SamplingParams exercising all sampling features.
    if model_runner.is_pooling_model:
        sampling_params = None
        pooling_params = PoolingParams()
    else:
        sampling_params = SamplingParams.for_sampler_warmup()
        pooling_params = None

    # Assign distinct block IDs per request per group. 0 null block, start from 1.
    next_block_id = 1

    def _alloc_blocks(num_blocks: int) -> list[int]:
        nonlocal next_block_id
        return list(range(next_block_id, next_block_id := next_block_id + num_blocks))

    # Step 1: Prefill all requests with 1 + decode_query_len prompt tokens each.
    new_reqs = [
        NewRequestData.from_request(
            Request(req_ids[i], prompt_token_ids, sampling_params, pooling_params),
            block_ids=tuple(_alloc_blocks(n) for n in prefill_block_counts),
            prefill_token_ids=prompt_token_ids,
        )
        for i in range(num_reqs)
    ]

    prefill_output = SchedulerOutput.make_empty()
    prefill_output.scheduled_new_reqs = new_reqs
    prefill_output.num_scheduled_tokens = {rid: prompt_len for rid in req_ids}
    prefill_output.total_num_scheduled_tokens = prompt_len * num_reqs
    prefill_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

    # Disable KV connector for warmup run.
    model_runner.kv_connector.set_disabled(True)
    worker_execute_model(prefill_output)

    if not model_runner.is_pooling_model:
        # Warm up sampler and perform a decode step for non-pooling models.

        grammar_output = None
        if model_runner.is_last_pp_rank:
            # Build a GrammarOutput to exercise the structured output bitmask
            # kernel during the prefill step.
            vocab_size = model_runner.model_config.get_vocab_size()
            bitmask_width = (vocab_size + 31) // 32
            grammar_bitmask = np.full(
                (len(req_ids), bitmask_width), fill_value=-1, dtype=np.int32
            )
            grammar_output = GrammarOutput(
                structured_output_request_ids=req_ids, grammar_bitmask=grammar_bitmask
            )

        worker_sample_tokens(grammar_output)

        # Step 2: Decode all requests with decode_query_len tokens each.
        cached_req_data = CachedRequestData.make_empty()
        cached_req_data.req_ids = list(req_ids)
        cached_req_data.num_computed_tokens = [prompt_len] * num_reqs
        cached_req_data.num_output_tokens = [1] * num_reqs
        new_block = any(decode_block_deltas)
        cached_req_data.new_block_ids = [
            tuple(_alloc_blocks(n) for n in decode_block_deltas) if new_block else None
            for _ in range(num_reqs)
        ]

        decode_output = SchedulerOutput.make_empty()
        decode_output.scheduled_cached_reqs = cached_req_data
        decode_output.num_scheduled_tokens = {
            req_id: decode_query_len for req_id in req_ids
        }
        if num_spec_steps > 0:
            decode_output.scheduled_spec_decode_tokens = {
                req_id: [0] * num_spec_steps for req_id in req_ids
            }
        decode_output.total_num_scheduled_tokens = sum(
            decode_output.num_scheduled_tokens.values()
        )
        decode_output.num_common_prefix_blocks = [0] * num_kv_cache_groups

        worker_execute_model(decode_output)
        worker_sample_tokens(None)

        sprint_decode_batch_sizes = _wonderful_warmup_sprint_decode_batch_sizes()
        if _wonderful_warmup_sprint_decode() and decode_query_len != 1:
            sprint_decode_len = decode_len + 1
            sprint_block_counts = [
                _warmup_block_count(sprint_decode_len, s) for s in kv_cache_specs
            ]
            sprint_block_deltas = [
                sprint - decode
                for sprint, decode in zip(sprint_block_counts, decode_block_counts)
            ]
            sprint_new_block = any(sprint_block_deltas)

            if not sprint_decode_batch_sizes:
                sprint_decode_batch_sizes = [num_reqs]
            next_req = 0
            for batch_size in sprint_decode_batch_sizes:
                warmup_req_ids = req_ids[next_req : next_req + batch_size]
                if len(warmup_req_ids) != batch_size:
                    break
                next_req += batch_size

                sprint_cached_req_data = CachedRequestData.make_empty()
                sprint_cached_req_data.req_ids = list(warmup_req_ids)
                sprint_cached_req_data.num_computed_tokens = [decode_len] * batch_size
                sprint_cached_req_data.num_output_tokens = [
                    1 + decode_query_len
                ] * batch_size
                sprint_cached_req_data.new_block_ids = [
                    (
                        tuple(_alloc_blocks(n) for n in sprint_block_deltas)
                        if sprint_new_block
                        else None
                    )
                    for _ in range(batch_size)
                ]

                sprint_decode_output = SchedulerOutput.make_empty()
                sprint_decode_output.scheduled_cached_reqs = sprint_cached_req_data
                sprint_decode_output.num_scheduled_tokens = {
                    req_id: 1 for req_id in warmup_req_ids
                }
                sprint_decode_output.total_num_scheduled_tokens = batch_size
                sprint_decode_output.num_common_prefix_blocks = [
                    0
                ] * num_kv_cache_groups

                logger.info(
                    "Warming Wonderful sourcegate sprint q=1 decode path "
                    "for batch_size=%d.",
                    batch_size,
                )
                worker_execute_model(sprint_decode_output)
                worker_sample_tokens(None)

    # Clean up - process finish_req_ids.
    cleanup_output = SchedulerOutput.make_empty()
    cleanup_output.finished_req_ids = set(req_ids)
    worker_execute_model(cleanup_output)

    # Wonderful long-prefill + MTP warmup (env-gated, DEFAULT OFF).
    # Runs after the short-warmup requests above are freed so their KV blocks
    # are reusable. The KV connector stays disabled for these passes.
    if _wonderful_long_warmup() and not model_runner.is_pooling_model:
        run_long_prefill_warmup(
            model_runner,
            worker_execute_model,
            worker_sample_tokens,
            _wonderful_long_warmup_prefill_tokens(),
        )
        batch_sizes = _long_warmup_capture_batch_sizes(model_runner)
        for label, req_id_prefix, sampling_params in _wonderful_mtp_warmup_params(
            model_runner.decode_query_len
        ):
            run_mtp_decode_warmup(
                model_runner,
                worker_execute_model,
                worker_sample_tokens,
                batch_sizes,
                sampling_params,
                req_id_prefix,
                label,
            )

    model_runner.kv_connector.set_disabled(False)
    torch.accelerator.synchronize()
