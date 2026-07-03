# MTP Two-Pool Native Dispatch Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a production-shaped two-pool MTP execution path that keeps first-speakable requests on vanilla q=1 decode and uses MTP-4 only for graduated requests.

**Architecture:** Introduce an explicit execution-mode contract before async placeholder mutation. Sprint rows remain scheduler-vanilla; spec rows keep existing MTP semantics. Native C++ partitioning is added only after the Python contract is proven correct, with no native call on sprint-only batches.

**Tech Stack:** vLLM V1 scheduler/model runner, Python dataclasses, torch custom ops under `_C_stable_libtorch`, CUDA/H100 runtime, existing Gemma4 MTP proposer.

---

## File Structure

- `vllm/v1/core/sched/output.py`: add execution-mode metadata to scheduler outputs.
- `vllm/v1/core/sched/scheduler.py`: classify requests, construct sprint/spec sub-outputs, and keep sprint rows free of speculative state.
- `vllm/v1/core/sched/async_scheduler.py`: mutate output placeholders according to per-row execution mode.
- `vllm/v1/engine/core.py`: execute and update sprint/spec sub-outputs independently.
- `vllm/v1/worker/gpu/model_runner.py`: add explicit sprint/spec execution entry points while preserving existing model forward code.
- `csrc/libtorch_stable/spec_decode/two_pool_dispatch.cpp`: native partition op for mixed batches after the Python contract is stable.
- `csrc/libtorch_stable/ops.h`: declare the native partition op.
- `csrc/libtorch_stable/torch_bindings.cpp`: register the native partition op.
- `CMakeLists.txt`: include the new native source file in `VLLM_STABLE_EXT_SRC`.
- `tests/v1/core/sched/test_wonderful_two_pool_contract.py`: scheduler accounting tests that reproduce the async negative-token failure without GPUs.

## Task 1: Add Execution Mode Metadata

**Files:**
- Modify: `vllm/v1/core/sched/output.py`

- [ ] **Step 1: Add a typed mode enum and per-request mode map**

```python
class WonderfulExecMode(enum.IntEnum):
    PREFILL = 0
    SPRINT = 1
    SPEC = 2
```

Add to `SchedulerOutput`:

```python
# req_id -> WonderfulExecMode
wonderful_exec_modes: dict[str, WonderfulExecMode] | None = None
```

- [ ] **Step 2: Keep the old bool only as a compatibility shim**

`wonderful_sprint_batch` remains for the current experimental path until the new sub-output path replaces it. New code must read `wonderful_exec_modes`.

- [ ] **Step 3: Validate syntax**

Run:

```bash
rtk proxy python3 -m py_compile vllm/v1/core/sched/output.py
```

Expected: no output and exit code `0`.

## Task 2: Encode The Scheduler Contract

**Files:**
- Modify: `vllm/v1/core/sched/scheduler.py`

- [ ] **Step 1: Add a single classifier**

```python
def _wonderful_exec_mode(self, request: Request) -> WonderfulExecMode:
    if request.is_prefill_chunk:
        return WonderfulExecMode.PREFILL
    if self._within_wonderful_sprint_pool(request):
        return WonderfulExecMode.SPRINT
    return WonderfulExecMode.SPEC
```

- [ ] **Step 2: Clear sprint speculative state before token accounting**

In the running-request scheduling loop, before computing `num_new_tokens`, use:

```python
exec_mode = self._wonderful_exec_mode(request)
if exec_mode is WonderfulExecMode.SPRINT:
    request.spec_token_ids = []
```

Then compute sprint tokens from vanilla length:

```python
if exec_mode is WonderfulExecMode.SPRINT:
    num_new_tokens = (
        request.num_tokens
        + request.num_output_placeholders
        - request.num_computed_tokens
    )
else:
    num_new_tokens = (
        request.num_tokens_with_spec
        + request.num_output_placeholders
        - request.num_computed_tokens
    )
```

- [ ] **Step 3: Assert the invariant in debug mode**

When `VLLM_WONDERFUL_SPEC_DEBUG_ZERO_SCHEDULE=1`, log and raise if a sprint request has `spec_token_ids` or scheduled spec decode tokens.

- [ ] **Step 4: Validate syntax**

Run:

```bash
rtk proxy python3 -m py_compile vllm/v1/core/sched/scheduler.py
```

Expected: no output and exit code `0`.

## Task 3: Fix Async Placeholder Mutation

**Files:**
- Modify: `vllm/v1/core/sched/async_scheduler.py`

- [ ] **Step 1: Read per-request execution mode**

For each scheduled request, derive:

```python
exec_mode = (
    scheduler_output.wonderful_exec_modes or {}
).get(req_id)
```

- [ ] **Step 2: Add only target placeholders for sprint rows**

```python
if exec_mode is WonderfulExecMode.SPRINT:
    cur_num_spec_tokens = 0
    request.spec_token_ids = []
else:
    cur_num_spec_tokens = len(spec_decode_tokens.get(req_id, ()))
    request.spec_token_ids = self._spec_token_placeholders
```

Keep:

```python
request.num_output_placeholders += (
    self.num_sampled_tokens_per_step + cur_num_spec_tokens
)
```

- [ ] **Step 3: Validate syntax**

Run:

```bash
rtk proxy python3 -m py_compile vllm/v1/core/sched/async_scheduler.py
```

Expected: no output and exit code `0`.

## Task 4: Add CPU Contract Tests

**Files:**
- Add: `tests/v1/core/sched/test_wonderful_two_pool_contract.py`

- [ ] **Step 1: Reproduce the stale-state failure**

Create a request object with:

```python
request.spec_token_ids = [11, 12, 13, 14]
request.num_output_placeholders = 6
request.num_computed_tokens = request.num_tokens + 5
request._output_token_ids.extend([101, 102])
```

Then mark it below the sprint cutoff and verify scheduling never computes a non-positive token count.

- [ ] **Step 2: Cover mixed sprint/spec mode**

Use two requests:

```python
sprint_request.num_output_tokens == 0
spec_request.num_output_tokens == 8
```

Expected:

```python
exec_modes[sprint_request.request_id] == WonderfulExecMode.SPRINT
exec_modes[spec_request.request_id] == WonderfulExecMode.SPEC
```

Also expected:

```python
sprint_request.spec_token_ids == []
spec_request.spec_token_ids != []
```

- [ ] **Step 3: Run the focused tests**

Run:

```bash
rtk proxy pytest tests/v1/core/sched/test_wonderful_two_pool_contract.py -q
```

Expected: both tests pass without requiring CUDA.

## Task 5: Split Engine Updates By Sub-Batch

**Files:**
- Modify: `vllm/v1/engine/core.py`
- Modify: `vllm/v1/core/sched/output.py`

- [ ] **Step 1: Add a sub-output container**

```python
@dataclass
class WonderfulTwoPoolOutput:
    sprint: SchedulerOutput | None
    spec: SchedulerOutput | None
```

- [ ] **Step 2: Execute sprint first**

In async scheduling, if both sub-outputs exist:

```python
sprint_future = self.model_executor.execute_model(sprint_output, non_block=True)
```

Process and stream `sprint_output` before running `take_draft_token_ids()` for spec.

- [ ] **Step 3: Keep update calls isolated**

Call:

```python
self.scheduler.update_from_output(sprint_output, sprint_model_output)
self.scheduler.update_from_output(spec_output, spec_model_output)
```

Never merge `num_scheduled_tokens` from sprint and spec before `update_from_output`.

- [ ] **Step 4: Validate syntax**

Run:

```bash
rtk proxy python3 -m py_compile vllm/v1/engine/core.py vllm/v1/core/sched/output.py
```

Expected: no output and exit code `0`.

## Task 6: Add Native Partition Op

**Files:**
- Add: `csrc/libtorch_stable/spec_decode/two_pool_dispatch.cpp`
- Modify: `csrc/libtorch_stable/ops.h`
- Modify: `csrc/libtorch_stable/torch_bindings.cpp`
- Modify: `CMakeLists.txt`

- [ ] **Step 1: Add the op declaration**

In `csrc/libtorch_stable/ops.h`:

```cpp
torch::stable::Tensor wonderful_two_pool_partition(
    const torch::stable::Tensor& generated_tokens,
    const torch::stable::Tensor& is_prefill,
    int64_t sprint_tokens);
```

- [ ] **Step 2: Register the op**

In `STABLE_TORCH_LIBRARY_FRAGMENT(_C, ops)`:

```cpp
ops.def(
    "wonderful_two_pool_partition(Tensor generated_tokens, Tensor is_prefill, "
    "int sprint_tokens) -> Tensor");
```

In the CPU or Composite implementation block:

```cpp
ops.impl("wonderful_two_pool_partition",
         TORCH_BOX(&wonderful_two_pool_partition));
```

- [ ] **Step 3: Implement the op**

`csrc/libtorch_stable/spec_decode/two_pool_dispatch.cpp`:

```cpp
#include "ops.h"

torch::stable::Tensor wonderful_two_pool_partition(
    const torch::stable::Tensor& generated_tokens,
    const torch::stable::Tensor& is_prefill,
    int64_t sprint_tokens) {
  STD_TORCH_CHECK(generated_tokens.device().is_cpu(),
                  "generated_tokens must be CPU");
  STD_TORCH_CHECK(is_prefill.device().is_cpu(), "is_prefill must be CPU");
  STD_TORCH_CHECK(generated_tokens.dim() == 1, "generated_tokens must be 1D");
  STD_TORCH_CHECK(is_prefill.dim() == 1, "is_prefill must be 1D");
  STD_TORCH_CHECK(generated_tokens.sizes()[0] == is_prefill.sizes()[0],
                  "input sizes must match");

  auto out = torch::stable::empty_like(generated_tokens);
  const auto n = generated_tokens.sizes()[0];
  const auto* generated = generated_tokens.data_ptr<int32_t>();
  const auto* prefill = is_prefill.data_ptr<bool>();
  auto* modes = out.mutable_data_ptr<int32_t>();

  for (int64_t i = 0; i < n; ++i) {
    if (prefill[i]) {
      modes[i] = 0;
    } else if (generated[i] < sprint_tokens) {
      modes[i] = 1;
    } else {
      modes[i] = 2;
    }
  }
  return out;
}
```

- [ ] **Step 4: Include the file in the stable extension**

In `CMakeLists.txt`, add:

```cmake
"csrc/libtorch_stable/spec_decode/two_pool_dispatch.cpp"
```

to `VLLM_STABLE_EXT_SRC`.

- [ ] **Step 5: Build locally or on the remote compile box**

Run in the same environment used for previous vLLM overlays:

```bash
rtk proxy python3 -m pip install -e . --no-build-isolation
```

Expected: extension builds and `torch.ops._C.wonderful_two_pool_partition` exists.

## Task 7: Bounded GPU Validation

**Files:**
- Update: `/Users/itay.n/Desktop/workspace/wonderful/.cache/gemma-spec-mlp-status.md`
- Update: `/Users/itay.n/Desktop/workspace/wonderful/.cache/gemma-spec-mlp-status.json`

- [ ] **Step 1: Verify a single assigned GPU is free**

Run remotely:

```bash
rtk proxy nvidia-smi --query-gpu=index,memory.used --format=csv,noheader
```

Expected: use exactly one GPU that is at `0 MiB`, never GPU0 if DSpark is active.

- [ ] **Step 2: Run c1/c4/c8 only**

Run the existing stress benchmark with 80 requests per rung. Stop after c8.

- [ ] **Step 3: Promotion decision**

Promote only if:

```text
c1 TTFS <= 150ms
c4 TTFS <= 180ms
c8 TTFS <= 200ms
failures == 0
accepted draft tokens/pass >= 2.5
```

- [ ] **Step 4: Cleanup**

Stop the endpoint, verify the GPU returns to `0 MiB`, and record tmux/log/artifacts in the status files.
