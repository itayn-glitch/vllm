# Gemma4 Sliding Prefill Production Patch Status

Updated: 2026-07-01

## Goal

Move the validated direct Gemma4 FP8 sliding-prefill harness into a real vLLM
source patch that can be endpoint A/B tested. Keep default behavior unchanged.

## Base And Scope

- Worktree:
  `/Users/itay.n/Desktop/workspace/wonderful/gemma-vllm-worktrees/sliding-prefill-prod`
- Branch: `wonderful/sliding-prefill-prod`
- Base: `wonderful/gemma4-latency` from
  `/Users/itay.n/Desktop/workspace/wonderful/gemma-vllm-wonderful`
- No integration-trunk edits.
- No remote endpoint or remote vLLM venv edits.

## Source Artifacts Used

- `gemma-vllm-wonderful/docs/wonderful/gemma4_latency_sota.md`
- `.cache/gemma-sota-fork-work/sliding_prefill_harness/STATUS_REVIEW.md`
- `.cache/gemma-sota-fork-work/sliding_prefill_harness/results.json`
- `.cache/gemma-sota-fork-work/sliding_prefill_harness/remote_run_harness.sh`
- `gemma-vllm-worktrees/epicurus-attention/docs/wonderful/epicurus_attention_status.md`
- Epicurus env-gated dispatch source for style comparison.

## Files Changed

- `vllm/envs.py`
- `vllm/v1/attention/backends/triton_attn.py`
- `vllm/v1/attention/ops/triton_gemma4_sliding_prefill_attention.py`
- `.cache/sliding-prefill-prod.md`
- `docs/wonderful/sliding_prefill_prod_status.md`

## Patch Summary

- Added `VLLM_USE_GEMMA4_SLIDING_PREFILL_SPECIALIZATION`, default `0`.
- Added `VLLM_GEMMA4_SLIDING_PREFILL_LOG_INTERVAL`, default `1000`.
- Added a production-path Triton op derived from the validated direct harness:
  `BLOCK_Q=8`, `TILE_N=64`, `num_warps=4`, `WINDOW=1024`.
- Routed from `TritonAttentionImpl.forward` before `unified_attention(...)` only
  when the env flag is enabled.
- Passed q/k/v descales into the custom Triton kernel as Python float scalar
  arguments from `layer._q_scale_float`, `layer._k_scale_float`, and
  `layer._v_scale_float`, removing per-program global scalar loads while keeping
  the same FP8 scale math.
- Returns to the generic unified attention path for every unsupported shape.
- Added per-attention-instance counters:
  attempts, hits, misses by reason, periodic summary log, and immediate first
  hit log with q/seq lengths.

## Eligibility

The source path currently requires:

- single sequence prefill (`cu_seqlens_q.numel()==2`, one `seq_lens` row);
- `max_seqlen_q > 1`, `q.shape[0] == max_seqlen_q`;
- Gemma4 sliding shape: `q=[*,32,256]`, `k/v=[blocks,16,16,256]`;
- `causal is True` and `window_size == (1023, 0)`;
- `KVQuantMode.FP8_PER_TENSOR`;
- FP8 query dtype matching `current_platform.fp8_dtype()`;
- scalar or stride-zero q/k/v descales;
- no softcap, output scale, alibi, sinks, mm prefix, chunk lookback, or TD mode;
- contiguous head lanes for q and output.

Unsupported calls are counted as misses and run the existing generic path.

## Local Validation

Passed:

```bash
rtk python3 -m py_compile \
  vllm/envs.py \
  vllm/v1/attention/backends/triton_attn.py \
  vllm/v1/attention/ops/triton_gemma4_sliding_prefill_attention.py
```

Result: exit `0`.

Passed:

```bash
rtk python3 -m py_compile \
  vllm/v1/attention/backends/triton_attn.py \
  vllm/v1/attention/ops/triton_gemma4_sliding_prefill_attention.py
```

Result: exit `0` after the scalar-scale launch patch.

Passed:

```bash
rtk git diff --check
```

Result: exit `0`, including after the scalar-scale launch patch.

Passed with local source-checkout warnings:

```bash
rtk env PYTHONPATH=. python3 -c "from vllm.v1.attention.ops.triton_gemma4_sliding_prefill_attention import gemma4_sliding_prefill_attention; print(gemma4_sliding_prefill_attention.__name__)"
```

Result: exit `0`, printed `gemma4_sliding_prefill_attention`.

Warnings:

- `vllm._version` is absent in this source checkout.
- Triton is not installed/compatible in the local Python, so GPU functions are
  unavailable locally.

Not available locally:

```bash
rtk python3 -m ruff check \
  vllm/envs.py \
  vllm/v1/attention/backends/triton_attn.py \
  vllm/v1/attention/ops/triton_gemma4_sliding_prefill_attention.py
```

Result: exit `1`, `/usr/local/bin/python3: No module named ruff`.

## Assumptions

- The validated direct harness remains the correctness and timing source of
  truth for this first source patch.
- The first endpoint pass should measure coverage before judging latency.
- The single-sequence restriction is intentional for this patch because the
  direct harness validated that shape; miss counters will show whether endpoint
  traffic needs a multi-sequence follow-up.
- This patch does not prove end-to-end latency until a built fork endpoint runs
  the production stress script.

## Endpoint A/B Next

Build or run a fork endpoint from this worktree. Candidate environment:

```bash
export VLLM_USE_GEMMA4_SLIDING_PREFILL_SPECIALIZATION=1
export VLLM_GEMMA4_SLIDING_PREFILL_LOG_INTERVAL=200
```

Use the same serving shape as the current baseline:

```bash
vllm serve RedHatAI/gemma-4-31B-it-FP8-Dynamic \
  --kv-cache-dtype fp8_e4m3 \
  --attention-backend triton_attn \
  --max-model-len 32768 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.94 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --generation-config vllm \
  --default-chat-template-kwargs '{"enable_thinking": false}'
```

Run baseline and candidate with the corrected one-GPU sequential workload.
Latency comparisons must use the canonical `stress_llm_endpoint.py` TTFS
definitions: headline TTFS is the earliest of `ttfs_24c` or `ttfs_punct`;
also report `ttfs_12c`, `ttfs_16c`, `ttfs_24c`, `ttfs_punct`, TTFT, total
latency, failures, output tokens/sec, and cache-hit source.

```bash
LLM_API_KEY=dummy python3 benchmarks/wonderful/stress_llm_endpoint.py \
  --url http://127.0.0.1:<port>/v1 \
  --model <served-model-name> \
  --rungs 4,8,15 \
  --requests-per-rung 80 \
  --max-tokens 128 \
  --mode sequential \
  --session-header x-session-id \
  --temperature 0 \
  --out /tmp/sliding_prefill_prod_seq_c4_c8.json
```

Capture endpoint logs and report:

- `Gemma4 sliding-prefill specialization first hit` presence/absence;
- final `attempts`, `hits`, `misses`, and top miss reasons;
- route/counter proof for q_len==1 decode calls (`miss_reasons` includes
  `decode`) and warm suffix-prefill calls (first-hit q/seq length plus
  nonzero hits, or explicit miss reason if not eligible);
- canonical stress-script TTFS fields only for latency comparison; no separate
  first8-token or ITL metric in this gate.

Promotion gate: keep disabled unless the built fork endpoint shows nonzero
coverage, no quality/tool/thinking regression, and stable c4/c8 latency wins
against the same baseline.

DP=2 and c15/c30 testing remain out of scope until this one-GPU c4/c8/c15 gate
shows a stable win.
