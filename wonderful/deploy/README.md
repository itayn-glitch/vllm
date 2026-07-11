# Together deploy sources — Gemma-4 31B "act2m7" DP image

Durable, git-tracked home for the deployment router + entrypoint (previously
lived only under ignored `.cache/together-image/`, review finding 7).

## Files

| File | Purpose |
|---|---|
| `local_router.py` | Session-sticky DP router (aiohttp) on :8000 in front of N vLLM workers. Suffix-miss-aware routing + **prewarm-gated readiness**. |
| `serve-entrypoint.sh` | Container entrypoint: launches `GPU_COUNT` workers (act2m7 flags, ROWS=120) then execs the router. |
| `test_local_router.py` | Pure-python unit tests (no server/GPU): fingerprint extend/reset/malformed, sticky/override/suffix-miss, LRU caps, prewarm-gate state machine incl. timeout valve. |

## Run tests

    python -m unittest test_local_router -v      # 25 cases

## v4 vs v3 (dp-router-v4, 2026-07-11)

1. **ROWS=120** — `VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS` default 120
   (rule: `max_num_seqs × (K+1) = 24×5`). v3 shipped 80, which silently baked
   the 2D kernel into >16-seq CUDA graphs.
2. **Prewarm-gated readiness** — `/health` returns 503 until backends are
   healthy AND the shared-prefix prewarm has completed.
   `PREWARM_REQUIRED` (default **1** when `WARMUP_PROMPT_FILE` is set, 0 when
   unset): when required, a missing warmup file, a prewarm failure, or
   exceeding `PREWARM_TIMEOUT_S` (default 180s) keeps `/health` at 503 so the
   deploy fails visibly instead of serving cold-prefix traffic.
   `PREWARM_ALLOW_DEGRADED=1` is the explicit override: failure/timeout grants
   readiness anyway with a loud log. `WARMUP_PROMPT_FILE` unset = skipped =
   ready on backend health alone (dev mode). Prewarm state (incl.
   required/allow_degraded) is in `/router/stats`.

3. **Rows invariant in the fork** (`vllm/v1/attention/backends/triton_attn.py`)
   — scratch rows are derived as `max(env ROWS, max_num_seqs ×
   (num_speculative_tokens+1))` with a warning when the env value was raised,
   so the silent 2D-kernel capture bug cannot recur from config drift. The
   image overlays this file as a late Docker layer (see Dockerfile).

## Deploy knobs (env)

`GPU_COUNT`, `WARMUP_PROMPT_FILE`, `PREWARM_TIMEOUT_S` (180),
`PREWARM_REQUIRED` (1 if warmup file set, else 0), `PREWARM_ALLOW_DEGRADED` (0),
`VLLM_ROUTER_SUFFIX_AWARE` (1), `MAX_NUM_SEQS` (24),
`VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS` (120), `SERVED_MODEL_NAME`,
`GROUPED` (0), `AB_MEDIUM` (0). Do **not** set `VLLM_API_KEY` (conflicts with
Together auth).
