# Gemma4 Promoted Optimizations

Updated: 2026-07-03

## Maintained Branch

- Fork: `/Users/itay.n/Desktop/workspace/wonderful/gemma-vllm-wonderful`
- Branch: `wonderful/gemma4-latency`
- Current promoted commit: `e6dc34d Promote Gemma MTP rows80 verifier candidate`

This branch is the maintained integration branch for promoted Gemma4 H100
latency work. Other worktrees may contain experiments, but they are not
production candidates unless listed here.

## Promoted Runtime Profile

Promoted for c1-c8 first-speakable TTFS:

```bash
export VLLM_USE_GEMMA4_SLIDING_PREFILL_SPECIALIZATION=1
export VLLM_USE_GEMMA4_GROUPED_DECODE_SPECIALIZATION=1
export VLLM_GEMMA4_GROUPED_DECODE_MIN_BATCH=15
export VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS=32
export VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_STAGES=1
unset VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_WARPS
```

Serving shape used for the promoted endpoint:

```bash
--kv-cache-dtype fp8_e4m3
--attention-backend triton_attn
--max-model-len 32768
--max-num-batched-tokens 4096
--max-num-seqs 16
--gpu-memory-utilization 0.94
--enable-prefix-caching
--enable-chunked-prefill
--generation-config vllm
--default-chat-template-kwargs '{"enable_thinking": false}'
```

## What Is Included

| Optimization | Status | Notes |
| --- | --- | --- |
| Sliding-prefill specialization | Promoted in profile | Enabled. Keeps default behavior off unless env-gated. |
| Unified decode launch tuning | Promoted in profile | `segments=32`, `num_stages=1`, no explicit `num_warps`. |
| Grouped q_len==1 sliding decode | Promoted with guard | Enabled only for batches `>=15` via `VLLM_GEMMA4_GROUPED_DECODE_MIN_BATCH=15`. |
| Decode route counters / harness | Included | Useful for proving 2D/3D/grouped route coverage during future runs. |
| Epicurus grouped global decode | Integrated experimental | Default off behind `VLLM_USE_GEMMA4_GROUPED_GLOBAL_DECODE_SPECIALIZATION=1`; direct kernel wins did not improve c1-c8 TTFS. |
| MTP4 small-q 3D verifier | Promoted default-off c1-c16 candidate | `rows80`, `segments=16` covers c1-c16 mechanically. Fresh post-commit c1-c8 improves over grouped-only; Copernicus-shaped c16 reproduces. Heavier c16 stress rows still vary. |

## Benchmark Gate

Canonical sequential benchmark, `temperature=0`, `x-session-id`, 80 requests per
rung, same endpoint script semantics where headline TTFS is the script `ttfs`
field:

| c | TTFT p50/p95 | TTFS p50/p95 | Total p50/p95 | Failures |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 69/82ms | 202/246ms | 918/1319ms | 0/80 |
| 2 | 90/107ms | 222/274ms | 1029/1389ms | 0/80 |
| 4 | 91/114ms | 236/306ms | 1140/1550ms | 0/80 |
| 8 | 99/214ms | 264/376ms | 1292/1738ms | 0/80 |

Remote artifacts:

- c1/c2/c4 rows: `/opt/dlami/nvme/gemma-latency-lab/decode-route-harness/decode_route_harness_20260701T214509Z/results/grouped_min15_candidate_c1_c2_c4_20260701T210232Z.rows.json`
- c4/c8/c15 summary: `/opt/dlami/nvme/gemma-latency-lab/decode-route-harness/decode_route_harness_20260701T214509Z/results/grouped_min15_candidate_c4_c8_c15.json`

Promotion caveat: this is the current best c1-c8 first-speakable candidate. It
is not the final 150ms target and is not promoted as a c15+ solution.

## Default-Off Spec Candidate

For c1-c16 only, the best speculative-decoding candidate is MTP4 with the
small-q 3D verifier route:

```bash
export VLLM_WONDERFUL_GEMMA4_MTP_V2_RUNNER=1
export VLLM_USE_GEMMA4_GROUPED_GLOBAL_DECODE_SPECIALIZATION=1
export VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D=1
export VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS=80
export VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS=16
export VLLM_WONDERFUL_SPEC_LAZY_PROPOSE=1
```

Rows80 is intentional, not a tuning accident: MTP4 verifies five query rows per
active sequence, so c16 requires `16 * 5 = 80` rows. This contract covers c1,
c4, c8, c15, and c16, and should reject c17+ unless the production target
explicitly changes.

Best served evidence from Copernicus' promotion runs:

| c | TTFT p50 | TTFS p50 | Total p50 | Notes |
| ---: | ---: | ---: | ---: | --- |
| 1 | 74ms | 136ms | 403ms | c1/c16 run |
| 4 | 99ms | 161ms | 549ms | c4/c8/c15 run |
| 8 | 82ms | 174ms | 555ms | c4/c8/c15 run |
| 15 | 98ms | 177ms | 522ms | c4/c8/c15 run |
| 16 | 97ms | 177ms | 553ms | c1/c16 run |

Remote artifacts:

- c4/c8/c15:
  `/opt/dlami/nvme/gemma-latency-lab/mtp4-smallq3d-r80-seg16-gpu1-20260702T221520Z/bench_c4_c8_c15_notiming_20260702T222056Z/smallq3d_r80_seg16_c4_c8_c15.json`
- c1/c16:
  `/opt/dlami/nvme/gemma-latency-lab/mtp4-smallq3d-r80-seg16-c1c16-gpu1-20260702T231108Z/bench_c1_c16_notiming_20260702T231602Z/smallq3d_r80_seg16_mtp4_c1_c16.json`

Decision: keep this as the c1-c16 default-off spec candidate. Do not run c24/c32
row sweeps for this lane. The remaining gap is early accepted-token coverage and
target/logits pass cost, not scratch-row capacity.

Fresh post-commit bench on `e6dc34d`:

| c | TTFT p50/p95 | TTFS p50/p95 | Total p50/p95 | Output tok/s | Failures |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 70/103ms | 115/179ms | 363/540ms | 133 | 0/80 |
| 4 | 78/134ms | 149/243ms | 482/692ms | 381 | 0/80 |
| 8 | 101/215ms | 172/299ms | 616/884ms | 522 | 0/80 |
| 16 | 153/404ms | 267/1154ms | 893/1774ms | 558 | 0/80 |

Artifact:

- `/opt/dlami/nvme/gbench/e6dc34d-g3-053411/postcommit_e6dc34d_mtp4_rows80_c1_c4_c8_c16_20260703T053909Z.json`

Post-commit metrics:

- Accepted tokens/pass: `2.75`.
- Draft-token acceptance: `68.8%`.
- Prefix-cache hit rate: `99.2%`.
- Preemptions: `0`.

Delta against the original grouped-only promoted baseline:

| c | Grouped-only TTFS p50 | MTP rows80 TTFS p50 | Delta |
| ---: | ---: | ---: | ---: |
| 1 | 202ms | 115ms | -87ms |
| 4 | 236ms | 149ms | -87ms |
| 8 | 264ms | 172ms | -92ms |

Interpretation: `e6dc34d` is stronger than grouped-only. The 80-request c16 row
is a heavier stress row with a different seed, not a direct replacement for the
Copernicus c16 artifact.

Copernicus-shape c16 isolation, same c1/c16 rungs, `45` requests/rung, seed
`28083388`:

| Variant | c1 TTFS p50/p95 | c16 TTFS p50/p95 | Failures |
| --- | ---: | ---: | ---: |
| Copernicus artifact | 136/231ms | 177/274ms | 0/45 |
| Repro with sprint/warmup envs | 137/208ms | 191/252ms | 0/45 |
| Repro without stale two-pool envs | 130/197ms | 173/278ms | 0/45 |

Isolation artifacts:

- With sprint/warmup envs:
  `/opt/dlami/nvme/gbench/repro-copernicus-c1c16-g3-054755/repro_copernicus_shape_c1_c16_20260703T055241Z.json`
- Without stale two-pool envs:
  `/opt/dlami/nvme/gbench/repro-notwopool-c1c16-g4-055354/repro_notwopool_shape_c1_c16_20260703T055849Z.json`

Conclusion: `e6dc34d` is not broken for c16 on the Copernicus benchmark shape.
The stale two-pool sprint/warmup envs are not required; the no-two-pool control
was slightly better at c16 p50. Treat 80/125-request c16 rows as separate stress
rows.

Promotion lock:

- Checked remote P5 state at `2026-07-03T05:13:52Z`.
- SSM command id: `3eac36c9-036d-4513-9d41-edf3bcc44f78`.
- All physical GPUs `0-7` were `0 / 81559 MiB`.
- No MTP/vLLM benchmark listeners remained on the checked ports.

## Explicitly Not Promoted

| Lane | Status | Reason |
| --- | --- | --- |
| Epicurus grouped global decode | Experimental | Source-integrated default-off. Direct harness positive and endpoint route hits confirmed, but canonical c1-c8 TTFS tied/regressed. |
| Stream overhead patch | Experimental | Compile-clean only; no endpoint A/B yet. |
| Legacy MTP-1 / MTP-2 / MTP-4 served variants | Rejected for TTFS | Better throughput/total in some cases, but canonical TTFS did not beat grouped/min15 profile before the small-q 3D verifier route. |
| Naive W4A8 / Q4 MLP | Rejected | Real-weight replay and logits/top-k gates showed unacceptable drift. Calibrated/hybrid/QAT lower-bit MLP remains active. |
| BF16 FA split/merge prefill | Rejected for now | Direct pieces were useful, but split/merge was not a promotion-ready latency win. |
| Hopper TMA/WGMMA decode rewrite | Rejected for q_len==1 paged KV decode | Audit did not justify this path for current warm decode. |

## Active Next Lane

The latest promoted-path Nsight profile shows warm c4/c8 CUDA time is dominated
by dense FP8 GEMM / MLP work, not attention. The active next lane is therefore:

- calibrated or hybrid W4A8 up/gate plus FP8 down replay;
- QAT or calibration if raw W4A8 drift remains too high;
- FP8 small-M GEMM kernel selection or fusion if lower-bit quality does not
  pass.

Generic FFN-skip / early-exit is not the current lane; that direction has
already been tried and should only be reopened with materially new evidence.

Scheduling/fusion notes:

- Multi-step scheduling is not a valid knob in this vLLM tree; the CLI explicitly
  removed the old multi-step arguments.
- `stream_interval > 1` can reduce output-processing frequency, but it withholds
  streamed deltas except the first token and interval boundaries, so it can hurt
  the canonical TTFS metric.
- The useful spec scheduling hook is `VLLM_WONDERFUL_SPEC_DELAY_TOKENS`: delay
  MTP/speculation until after the first speakable chunk, then use speculation
  for total latency/throughput without charging TTFS for verifier/proposer tax.
- Fusion work should target the dense MLP path first: gate/up projection,
  activation/quantization, and down projection. Sampler/logits are not currently
  a measured bottleneck.

## Worktree Policy

When a profile is promoted:

1. Commit the exact benchmarked source into `gemma-vllm-wonderful`.
2. Record the runtime profile and artifact paths in this document and the
   corresponding `.cache` ledger.
3. Remove the merged worktree and delete the merged side branch.
4. Keep rejected or experimental worktrees only if they still own unpromoted
   follow-up work.
