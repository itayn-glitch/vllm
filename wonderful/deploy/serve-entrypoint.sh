#!/usr/bin/env bash
# Serve the fully-optimized Gemma-4 31B stack (our vLLM fork), OpenAI-compatible.
# DP-inside-the-container: GPU_COUNT workers (one per GPU, ports 8100..810N-1) behind
# the session-sticky router local_router.py on :8000 (Together's port).
# Env flag names verified against the fork's vllm/envs.py + model_runner.py.
set -euo pipefail

# Prod-readiness (audit/prod-readiness): never write core dumps. A segfaulting
# engine can dump a multi-GB core into the container's writable layer and fill
# the limited Together ephemeral disk (which then breaks prefix-cache / logging).
ulimit -c 0 || true

MODEL="${MODEL:-/models/gemma4-fp8}"              # RedHatAI/gemma-4-31B-it-FP8-Dynamic (mounted volume)
DRAFT="${DRAFT:-/models/gemma4-assistant}"        # google/gemma-4-31B-it-assistant  (MTP draft; mounted)
PORT="${PORT:-8000}"                              # router listen port (Together health/API)
GPU_COUNT="${GPU_COUNT:-1}"                       # DP degree = number of GPUs given to the container
BACKEND_BASE_PORT="${BACKEND_BASE_PORT:-8100}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-24}"   # 16->24 measured 2026-07-10: c30 TTFS -9%, c30 TTFT p95 -23%, no low-rung cost
MAX_MODEL_LEN="${MAX_MODEL_LEN:-32768}"

# torch's bundled nvidia-* libs (cuBLAS/cuDNN/NCCL/etc.) must be on the loader path
# so vllm + the standalone flash .so resolve at import time.
NVLIBS="$(python -c 'import os,glob,nvidia; b=os.path.dirname(nvidia.__file__); print(":".join(sorted(glob.glob(os.path.join(b,"*","lib")))))' 2>/dev/null || true)"
export LD_LIBRARY_PATH="${NVLIBS:+$NVLIBS:}/usr/local/cuda-13.0/lib64:${LD_LIBRARY_PATH:-}"

# --- Runtime flags: EXACTLY the CONFIRMED shipped arm "act2m7" (rb2 bench, passed the
#     promotion gate). No extras: SPEC_LAZY_PROPOSE and min-batch guards were never
#     measured -> AB_MEDIUM only. ---
export VLLM_WONDERFUL_FLASH_GLOBAL="${VLLM_WONDERFUL_FLASH_GLOBAL:-1}"                  # FA3 fp8 head-512 GLOBAL
export VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q="${VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q:-32}"     # flash prefill-only; q=5 verify stays on 3D Triton
export VLLM_WONDERFUL_GEMMA4_MTP_V2_RUNNER="${VLLM_WONDERFUL_GEMMA4_MTP_V2_RUNNER:-1}"  # MTP v2 runner
export VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D="${VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D:-1}"          # split-KV q>1 verifier
export VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS="${VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS:-120}"  # RULE: max_num_seqs x (K+1) = 24x5. 80 silently baked the 2D kernel into graphs >16 seqs (measured: c18-22 -4/-6% p50, -7/-9% p95; +21MB scratch). Adopted 2026-07-11 for next image build.
export VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS="${VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS:-16}"
# Grouped decode: OFF by default — measured act2m7 (no grouped) beats the grouped combo
# warm (rb2). GROUPED=1 re-enables the trio as the A/B path.
if [ "${GROUPED:-0}" = "1" ]; then
  export VLLM_USE_GEMMA4_GROUPED_DECODE_SPECIALIZATION="${VLLM_USE_GEMMA4_GROUPED_DECODE_SPECIALIZATION:-1}"
  export VLLM_USE_GEMMA4_GROUPED_GLOBAL_DECODE_SPECIALIZATION="${VLLM_USE_GEMMA4_GROUPED_GLOBAL_DECODE_SPECIALIZATION:-1}"
  export VLLM_GEMMA4_GROUPED_GLOBAL_DECODE_MIN_KV_LEN="${VLLM_GEMMA4_GROUPED_GLOBAL_DECODE_MIN_KV_LEN:-2048}"
else
  export VLLM_USE_GEMMA4_GROUPED_DECODE_SPECIALIZATION=0
  export VLLM_USE_GEMMA4_GROUPED_GLOBAL_DECODE_SPECIALIZATION=0
  unset VLLM_GEMMA4_GROUPED_GLOBAL_DECODE_MIN_KV_LEN 2>/dev/null || true
fi

# Explicit: the measured arms ran with the default 8192; pin it so it can't drift.
EXTRA_SERVE=(--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-8192}")

# --- MEDIUM-confidence levers (A/B-later, NOT measured). Enable with AB_MEDIUM=1. ---
if [ "${AB_MEDIUM:-0}" = "1" ]; then
  export VLLM_USE_GEMMA4_SLIDING_PREFILL_SPECIALIZATION=1
  export VLLM_GEMMA4_GROUPED_DECODE_MIN_BATCH=15
  export VLLM_WONDERFUL_TRITON_ATTN_DECODE_NUM_STAGES=1
  export VLLM_WONDERFUL_SPEC_LAZY_PROPOSE=1
  EXTRA_SERVE=(--max-num-batched-tokens 4096 --gpu-memory-utilization 0.94)
fi

# K=3 PROMOTED over K=4 for TTFS (static-K ladder, 2026-07-11,
# results/static-k-ladder/: K3 beats K4 at c5/c8/c15 TTFS p50 by
# -2.6/-4.7/-9.1% with 3/4-seed consistency; cost +4-6% total_p50 —
# TTFS-first SLA wins per standing priority). NUM_SPEC=4 re-selects K4
# (the total_p50 / tool-done choice). ROWS=120 still covers 24x(3+1)=96.
# Dockerfile bakes ENV NUM_SPEC=3 — keep both in sync (baked ENV overrides :-).
NUM_SPEC="${NUM_SPEC:-3}"
SPEC="{\"method\":\"gemma4_mtp\",\"model\":\"${DRAFT}\",\"num_speculative_tokens\":${NUM_SPEC}}"

# ADOPTED 2026-07-09: kill request-1 JIT spike (1025-1728ms -> ~60ms TTFT, no steady-state cost)
export VLLM_WONDERFUL_LONG_WARMUP="${VLLM_WONDERFUL_LONG_WARMUP:-1}"

# v5 (P1 review fix): prewarm-required by default — MUST match the Dockerfile's
# baked ENV (baked ENV overrides these `:-` defaults; keep both in sync).
# Deployer places the shared prefix at /models/warmup-prompt.txt; a missing or
# empty file / failed warmup / no cached_tokens evidence holds /health at 503.
export PREWARM_REQUIRED="${PREWARM_REQUIRED:-1}"
export WARMUP_PROMPT_FILE="${WARMUP_PROMPT_FILE:-/models/warmup-prompt.txt}"
export PREWARM_ALLOW_DEGRADED="${PREWARM_ALLOW_DEGRADED:-0}"

# Model rename (next build, Itzik 2026-07-13): serve BOTH names — primary
# wonderful/gemma-4-31b-it (new) + back-compat alias wonderful/gemma-ttfs so
# existing callers keep working through the transition. vLLM --served-model-name
# is nargs=+: every name is registered in /v1/models and accepted in the request
# `model` field. Override via space-separated SERVED_MODEL_NAME (Dockerfile
# bakes the same default — keep both in sync; baked ENV overrides this :-).
read -r -a SERVED_NAMES <<< "${SERVED_MODEL_NAME:-wonderful/gemma-4-31b-it wonderful/gemma-ttfs}"

serve_args=(
  --host 127.0.0.1
  --served-model-name "${SERVED_NAMES[@]}"
  --trust-remote-code
  # P0 fix 2026-07-09: without these, ANY tool call 400s (voice agents need tools)
  --enable-auto-tool-choice
  --tool-call-parser gemma4
  --kv-cache-dtype fp8_e4m3
  --attention-backend TRITON_ATTN
  --no-enable-flashinfer-autotune
  --max-num-seqs "${MAX_NUM_SEQS}"
  --max-model-len "${MAX_MODEL_LEN}"
  --enable-prefix-caching
  --enable-chunked-prefill
  --speculative-config "${SPEC}"
  "${EXTRA_SERVE[@]}"
)

# Optional A/B knob (default OFF — do NOT bake): gemma4 reasoning parser for
# thinking-mode SSE (`reasoning_content` deltas). WARNING: with a reasoning
# parser configured the lazy-parser guard (60ec09593) engages the per-token
# parser for EVERY streamed request — the exact v5 warm-TTFS regression class
# (+22-43%). Never enable without a version-bench.
if [ -n "${REASONING_PARSER:-}" ]; then
  serve_args+=(--reasoning-parser "${REASONING_PARSER}")
fi

# --- launch one worker per GPU on BACKEND_BASE_PORT+i, then the router on $PORT ---
# Prod-readiness: we supervise (do NOT `exec` the router) so that (a) bash reaps
# child zombies, (b) if ANY worker OR the router exits we tear the whole
# container down FAST (fail-fast -> Together restarts + re-prewarms) instead of
# leaving the router to serve/503 against a dead engine for up to
# WORKER_LOAD_TIMEOUT_S, and (c) SIGTERM from Together is forwarded for a clean
# stop.
pids=()
got_term=0

shutdown() {
  echo "[entrypoint] shutting down: signalling ${pids[*]}"
  kill -TERM "${pids[@]}" 2>/dev/null || true
}
on_term() { got_term=1; shutdown; }
trap on_term TERM INT

for i in $(seq 0 $((GPU_COUNT - 1))); do
  wport=$((BACKEND_BASE_PORT + i))
  echo "[entrypoint] starting worker $i on GPU $i, port $wport"
  CUDA_VISIBLE_DEVICES=$i vllm serve "${MODEL}" --port "$wport" "${serve_args[@]}" \
    > >(sed -u "s/^/[w$i] /") 2>&1 &
  pids+=($!)
done

echo "[entrypoint] starting session-sticky router on :$PORT ($GPU_COUNT backend(s))"
export GPU_COUNT PORT BACKEND_BASE_PORT
python /usr/local/bin/local_router.py &
pids+=($!)

# Block until the FIRST child (any worker or the router) exits, then fail-fast.
# NOTE: `wait -n` returns the dead child's (nonzero) exit code — under
# `set -e` a bare `wait -n` would kill the script RIGHT HERE, skipping the
# shutdown/reap below. The if-wrapper keeps errexit from firing so the
# cleanup path always runs.
if wait -n "${pids[@]}"; then ec=0; else ec=$?; fi
# Exit semantics: a child exiting CLEANLY (code 0) without PID 1 having
# received SIGTERM is still an UNEXPECTED death (a worker/router should run
# forever) -> exit nonzero so the platform restarts the container. A
# platform-initiated SIGTERM shutdown exits 0 (expected, regardless of the
# code `wait -n` observed while being interrupted by the trap).
if [ "$got_term" -eq 1 ]; then
  echo "[entrypoint] SIGTERM-initiated shutdown -> exiting 0"
  ec=0
elif [ "$ec" -eq 0 ]; then
  echo "[entrypoint] child exited cleanly WITHOUT SIGTERM -> unexpected; forcing nonzero exit"
  ec=1
fi
echo "[entrypoint] a child process exited (code $ec) -> tearing down container for restart"
shutdown
wait 2>/dev/null || true
echo "[entrypoint] all children reaped; exiting $ec"
exit "$ec"
