# MTP Two-Pool Native Dispatch Contract

Updated: 2026-07-02T09:32:12Z

## Goal

Make MTP useful for first-speakable TTFS by preserving the fast vanilla q=1 decode path for requests that have not reached the first-speakable cutoff, while still using MTP-4 for mature requests where its acceptance rate pays for the verifier cost.

The current best stable source-gated result is sync `sprint=1`: c1/c4/c8 TTFS `169/199/227ms`, accepted draft tokens per pass `2.693`, and per-position acceptance `[0.850, 0.727, 0.612, 0.505]`. It improves over grouped and hot MTP but misses the `150ms` target. Async still corrupts scheduler accounting.

## Source Evidence

- Scheduler request length is `len(all_token_ids) + len(spec_token_ids)`: `vllm/v1/request.py`.
- Running request scheduling computes:
  `num_tokens_with_spec + num_output_placeholders - num_computed_tokens`:
  `vllm/v1/core/sched/scheduler.py`.
- Async scheduling increments `num_output_placeholders` and installs draft placeholders before actual draft IDs exist:
  `vllm/v1/core/sched/async_scheduler.py`.
- Engine async queue can schedule a new batch before consuming the prior output and then later calls `take_draft_token_ids()`:
  `vllm/v1/engine/core.py`.
- The previous two-pool source gate failed in async with negative scheduled tokens after placeholder/spec state crossed the sprint/spec boundary.

## Current Flow

```mermaid
flowchart TD
    A["EngineCore.step"] --> B["Scheduler.schedule"]
    B --> C["Request length = prompt + output + spec_token_ids"]
    C --> D["num_scheduled = num_tokens_with_spec + placeholders - computed"]
    D --> E["AsyncScheduler adds output placeholders"]
    E --> F["GPUModelRunner.execute_model"]
    F --> G["Target forward"]
    G --> H["sample_tokens"]
    H --> I["speculator.propose"]
    I --> J["DraftTokensHandler"]
    J --> K["EngineCore.post_step / take_draft_token_ids"]
    K --> L["Scheduler.update_draft_token_ids"]
    L --> C
```

Failure mode:

```mermaid
flowchart TD
    A["Request starts below sprint cutoff"] --> B["Scheduler tries to clear spec"]
    C["Async prior step has placeholders or draft IDs"] --> D["num_tokens_with_spec / placeholders drift"]
    B --> D
    D --> E["num_scheduled_tokens <= 0"]
    E --> F["Scheduler.update_from_output assertion"]
```

## Required Contract

The optimized path must make execution mode explicit and keep sprint rows out of speculative scheduler state.

### Execution Modes

- `EXEC_MODE_PREFILL`: normal prefill or chunked prefill.
- `EXEC_MODE_SPRINT`: generated tokens before the first-speakable cutoff; must run as vanilla q=1 decode.
- `EXEC_MODE_SPEC`: generated tokens at or beyond the cutoff; may run MTP verification.

### Invariants

1. A scheduled request belongs to exactly one execution mode in a scheduler step.
2. `EXEC_MODE_SPRINT` rows expose no scheduler-visible speculative state:
   - `spec_token_ids == []`
   - `scheduled_spec_decode_tokens` has no entry for the request
   - `num_output_placeholders` increases only by sampled target tokens
   - `num_spec_tokens_to_schedule == 0` for that row
3. `EXEC_MODE_SPEC` rows keep existing MTP semantics:
   - scheduler may include draft token IDs
   - output placeholders cover target plus verifier slots
   - draft IDs are updated only for requests still in spec mode
4. Mixed batches must be partitioned before output placeholder mutation.
5. `update_from_output` must receive one positive `num_scheduled_tokens` value per request in each sub-batch.
6. Request migration from sprint to spec happens only after sampled output tokens are committed.
7. KV block ownership stays with the same request across migration. The native path may partition execution payloads but must not create a second logical request.
8. Sprint-only steps must have the same hot path as grouped q=1, except for one cheap mode check that can be disabled behind an env flag.

## Target Flow

```mermaid
flowchart TD
    A["EngineCore.step"] --> B["Scheduler.schedule base work"]
    B --> C["Native/native-ready mode partition"]
    C --> D{"Any sprint rows?"}
    C --> E{"Any spec rows?"}
    D -->|yes| F["Sprint SchedulerOutput: vanilla q=1"]
    E -->|yes| G["Spec SchedulerOutput: q=1+K verifier"]
    F --> H["GPUModelRunner.execute_sprint"]
    G --> I["GPUModelRunner.execute_spec"]
    H --> J["sample sprint tokens"]
    I --> K["sample accepted MTP tokens"]
    J --> L["Scheduler.update_from_output sprint"]
    K --> M["Scheduler.update_from_output spec"]
    L --> N["Commit outputs / stream"]
    M --> N
```

The sprint output can be returned before spec proposal work. That is the TTFS boundary we need: sprint rows do not wait for q=5 verifier or proposer work from mature rows.

## Native Option

The native option is a C++/torch-extension partition and dispatch helper, not a new CUDA attention kernel.

### Why This Is The Correct First Native Layer

- The expensive bug is scheduler-visible state corruption, not a missing attention kernel.
- The existing q=1 grouped Triton specialization is already active.
- Proposer fusion can recover only about `5-6ms`; the TTFS gap is driven by q=5 verifier/scheduler shape.
- The first native contract should therefore guarantee mode partitioning and prevent Python/async placeholder leakage.

### Proposed Files

- Modify: `vllm/v1/core/sched/output.py`
- Modify: `vllm/v1/core/sched/scheduler.py`
- Modify: `vllm/v1/core/sched/async_scheduler.py`
- Modify: `vllm/v1/engine/core.py`
- Modify: `vllm/v1/worker/gpu/model_runner.py`
- Add: `csrc/libtorch_stable/spec_decode/two_pool_dispatch.cpp`
- Modify: `csrc/libtorch_stable/ops.h`
- Modify: `csrc/libtorch_stable/torch_bindings.cpp`
- Modify: `CMakeLists.txt`
- Add tests under `tests/v1/core/sched/` for mixed sprint/spec accounting.

### Native Op Shape

The first native op should accept contiguous CPU tensors prepared once by the scheduler:

```text
wonderful_two_pool_partition(
  generated_tokens: Tensor[int32],
  is_prefill: Tensor[bool],
  sprint_tokens: int
) -> Tensor[int32]
```

Return mode values:

- `0`: prefill
- `1`: sprint
- `2`: spec

For the sprint-only case, do not call the op. The Python scheduler already knows `num_scheduled_tokens` is non-empty and can use the existing q=1 path. The native op exists for mixed batches and for the later C++ dispatcher, where Python row loops become visible.

### Promotion Gate

Promote only after all are true:

- c1/c4/c8 canonical TTFS improves over sync `sprint=1` and grouped.
- No failed requests at c1/c4/c8 with at least 80 requests per rung.
- Async scheduling is stable with no `num_scheduled_tokens <= 0` debug lines.
- MTP acceptance remains near current MTP-4 quality: accepted draft tokens per pass at least `2.5`.
- All experimental endpoints are stopped after benchmarks.

## Rejected Shortcuts

- More env-flag delay sweeps: already exhausted.
- Lower q as the primary fix: MTP-1 and MTP-2 lost too much amortization.
- Proposer-only fusion as the primary fix: measured proposer p50 was much smaller than the q=5 verifier tax.
- Mounting Layer48 now: the current adapter fails canonical boundary acceptance.
