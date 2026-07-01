# Gemma4 Decode Split-K Status

Updated: 2026-07-01

## Current Route

Warm decode for the Gemma4 FP8 Dynamic H100 TRITON_ATTN path currently routes
through `TritonAttentionImpl.forward(...)` into
`vllm/v1/attention/ops/triton_unified_attention.py::unified_attention(...)`.

`vllm/v1/attention/ops/triton_decode_attention.py` is present and implements a
two-stage split-K decode kernel, but it is not wired into the Gemma4
`TritonAttentionImpl` path. Existing imports of that file are in MLA and
TurboQuant-related paths, not the generic Gemma4 TRITON_ATTN backend.

## c4/c8/c15 `use_3d`

For decode-shaped traffic, `max_seqlen_q == 1`. The unified attention wrapper
sets `use_3d=True` when all segmented softmax buffers exist, there is no
prefill request, `num_seqs <= seq_threshold_3D`, and
`VLLM_BATCH_INVARIANT` is false.

For the Gemma4 FP8 shape validated by the sliding-prefill work,
`num_heads_q=32`, `num_heads_kv=16`, `head_size=256`, so the default threshold
is:

```text
seq_threshold_3D = MIN_LAUNCH_GRID_SIZE_2D // num_heads_kv = 128 // 16 = 8
```

When decode CUDA graphs are enabled, the threshold is snapped to the nearest
configured capture size. With the endpoint runner's `--max-num-seqs 16`, the
default capture-size list includes `1,2,4,8,16,24,32`, so the nearest value to
`8` remains `8`.

Expected route for warm decode in the corrected one-GPU endpoint gate:

- c4: `num_seqs=4 <= 8`, so `use_3d=True`.
- c8: `num_seqs=8 <= 8`, so `use_3d=True`.
- c15: `num_seqs=15 > 8`, so `use_3d=False` and the unified attention 2D
  decode launch is expected.

This still needs endpoint log/counter confirmation because any explicit
capture-size override or `VLLM_BATCH_INVARIANT=1` would change the route.

## Segment Defaults

`NUM_PAR_SOFTMAX_SEGMENTS` defaults to `16` in
`vllm/v1/attention/backends/triton_attn.py`.

The metadata builder allocates per-layer segmented softmax buffers shaped by:

```text
(seq_threshold_3D, num_heads_q, NUM_PAR_SOFTMAX_SEGMENTS, head_size_padded)
```

On the 3D route, unified attention launches the attention kernel with grid:

```text
(total_num_q_blocks, num_kv_heads, NUM_PAR_SOFTMAX_SEGMENTS)
```

and then launches `reduce_segments(...)`.

## Smallest Safe Experiment

First direct harness, then endpoint:

1. Add default-off env gates in attention source only:
   - `VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS`
   - `VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_STAGES`
   - `VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_WARPS`
   - optional route/counter log for decode `use_3d` hit/miss via
     `VLLM_GEMMA4_DECODE_ROUTE_LOG_INTERVAL`.
2. In a direct harness, hold Gemma4 FP8 decode shape constant:
   - `B in {4,8,15}`
   - `Hq=32`, `Hk=16`, `D=256`, `block_size=16`
   - sliding and global layer window shapes covered separately if possible.
3. Sweep unified 3D segmented decode first:
   - `segments={1,2,4,8,16,32}`
   - `num_stages={1,2,3}`
4. Only after the unified sweep works, compare against
   `triton_decode_attention.py` using an adapter/harness that proves the
   `block_table`/paged-KV layout maps correctly to that kernel's
   `req_to_token`/`b_seq_len` contract.

Do not route endpoint traffic to the two-stage split-K kernel until the direct
harness shows correctness and no layout mismatch. Keep every source change
default-off and reversible.

## Source Prep Status

The default-off source prep is now present in this worktree:

- `vllm/envs.py`
  - `VLLM_GEMMA4_DECODE_ROUTE_LOG_INTERVAL`
  - `VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS`
  - `VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_STAGES`
  - `VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_WARPS`
- `vllm/v1/attention/backends/triton_attn.py`
  - route counters before the unified-attention fallback;
  - log line:
    `Gemma4 unified attention route stats: attempts=... decode_3d=... decode_2d=...`;
  - decode launch knob forwarding into `unified_attention(...)`.
- `vllm/v1/attention/ops/triton_unified_attention.py`
  - optional decode-only `num_stages` / `num_warps` launch kwargs.
- `benchmarks/wonderful/gemma4_decode_route_harness.py`
  - direct Gemma4 FP8 paged-KV decode timing harness with
    `B in {4,8,15}`, `Hq=32`, `Hk=16`, `D=256`, `block_size=16`.

Example harness command:

```bash
CUDA_VISIBLE_DEVICES=5 \
TRITON_CACHE_DIR=/opt/dlami/nvme/gemma-latency-lab/decode-route-harness/triton_cache \
python benchmarks/wonderful/gemma4_decode_route_harness.py \
  --batches 4,8,15 \
  --seq-len 4096 \
  --segments 1,2,4,8,16,32 \
  --num-stages none,1,2,3 \
  --num-warps none,4,8 \
  --out /opt/dlami/nvme/gemma-latency-lab/decode-route-harness/results.json
```

Example endpoint counter env for the next source-integrated candidate:

```bash
export VLLM_GEMMA4_DECODE_ROUTE_LOG_INTERVAL=200
export VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS=16
unset VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_STAGES
unset VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_WARPS
```

DP=2 and c15/c30 endpoint testing are out of scope until one-GPU c4/c8/c15
results show a stable win.

## Hopper PTX/SASS Audit Gate

The decode lane must verify Hopper-native instruction claims from generated
code before making any broad kernel rewrite. Static Python source inspection is
not enough because Triton lowers through TTIR/TTGIR/LLVM/PTX and may change the
final instruction mix.

Audit targets:

- current Gemma4 warm-decode path:
  `vllm/v1/attention/ops/triton_unified_attention.py`;
- any Epicurus/grouped decode candidate before it is routed to endpoint
  traffic, especially
  `vllm/v1/attention/ops/triton_gemma4_grouped_decode_attention.py` in the
  Epicurus worktree;
- optional comparator:
  `vllm/v1/attention/ops/triton_decode_attention.py` two-stage split-K kernel
  once a direct harness proves the paged-KV layout contract.

The endpoint or direct harness must run with an isolated Triton cache so the
compiled artifacts can be tied to the tested code and shape:

```bash
RUN_DIR=/opt/dlami/nvme/gemma-latency-lab/fork-endpoint-runner/run_20260701T153735Z
export CUDA_VISIBLE_DEVICES=5
export TRITON_CACHE_DIR="$RUN_DIR/audit/triton_cache_sliding_prefill_endpoint"
export VLLM_USE_GEMMA4_SLIDING_PREFILL_SPECIALIZATION=1
export VLLM_GEMMA4_SLIDING_PREFILL_LOG_INTERVAL=200
```

After the canonical c4/c8/c15 endpoint run warms decode, capture the generated
artifacts:

```bash
AUDIT_DIR="$RUN_DIR/audit/ptx_sass_$(date -u +%Y%m%dT%H%M%SZ)"
mkdir -p "$AUDIT_DIR"
find "$TRITON_CACHE_DIR" -type f | sort > "$AUDIT_DIR/triton_cache_files.txt"
grep -RInE 'triton_unified_attention|triton_decode_attention|gemma4_grouped|_attn' \
  "$TRITON_CACHE_DIR" > "$AUDIT_DIR/kernel_name_hits.txt" || true
grep -RInE 'wgmma\.mma_async|mma\.sync|cp\.async\.bulk\.tensor|ldmatrix|LDG\.128|ldg\.128' \
  "$TRITON_CACHE_DIR" > "$AUDIT_DIR/ptx_instruction_hits.txt" || true
find "$TRITON_CACHE_DIR" -type f -name '*.ptx' -print0 \
  | xargs -0 -r cp -t "$AUDIT_DIR"
find "$TRITON_CACHE_DIR" -type f -name '*.cubin' -print0 \
  | xargs -0 -r -I{} sh -c 'cuobjdump --dump-sass "$1" > "$2/$(basename "$1").sass"' sh {} "$AUDIT_DIR"
grep -RInE 'WGMMA|MMA|CP\.ASYNC|CPASYNC|TMA|LDMATRIX|LDG(\.E)?\.128|LDG\.128|UTMA' \
  "$AUDIT_DIR" > "$AUDIT_DIR/sass_instruction_hits.txt" || true
```

Evidence table to fill before any implementation:

| Kernel | Shape | Artifact path | PTX hits | SASS hits | Decision |
| --- | --- | --- | --- | --- | --- |
| unified attention decode | q_len=1, c4/c8/c15, Gemma4 FP8 paged KV | pending compiled endpoint cache | pending | pending | pending |
| Epicurus/grouped decode | q_len=1, c4/c8/c15, Gemma4 FP8 paged KV | pending compiled endpoint or direct harness cache | pending | pending | pending |
| two-stage split-K decode | q_len=1, c4/c8/c15, adapter-proven paged KV | pending direct harness cache | pending | pending | pending |

Decision rule:

- If current unified decode already emits the relevant Hopper-native memory and
  matrix instructions for the tested shape, prioritize split-K/reduce tuning,
  register-pressure reduction, segment count, and launch-shape tuning before a
  rewrite.
- If it emits only older `mma.sync`/scalar-vector load patterns and the profile
  shows math or memory-pipeline pressure that a Hopper-native kernel can
  address, WGMMA/TMA becomes a candidate target.
- `q_len==1` paged decode is constrained by block-table gathers. TMA
  (`cp.async.bulk.tensor`) expects descriptor/tile-shaped memory access; it may
  not fit arbitrary paged-KV block-table gathers unless K/V are first staged
  into contiguous tiles or the kernel uses a specialized descriptor path.
- The first safe endpoint experiment remains the reversible
  `segments={1,2,4,8,16,32}` and `num_stages={1,2,3}` sweep. A WGMMA/TMA
  rewrite only starts after the audit shows the current path is missing
  Hopper-native instructions in a way that matters for the measured bottleneck.

Benchmark comparability is unchanged: endpoint latency comparisons use the
canonical Wonderful `stress_llm_endpoint.py` sequential c4/c8/c15 run with
`x-session-id`, temperature `0`, and the script's existing headline TTFS,
`ttfs_12c`, `ttfs_16c`, `ttfs_24c`, and `ttfs_punct` definitions.
