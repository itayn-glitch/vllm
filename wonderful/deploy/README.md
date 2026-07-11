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
   healthy AND the shared-prefix prewarm has completed. Safety valve: if
   `WARMUP_PROMPT_FILE` is unset/missing, or prewarm fails/exceeds
   `PREWARM_TIMEOUT_S` (default 180s), readiness is granted anyway with a loud
   log — a deploy can never deadlock on a bad warmup file. Prewarm state is in
   `/router/stats`.

## Deploy knobs (env)

`GPU_COUNT`, `WARMUP_PROMPT_FILE`, `PREWARM_TIMEOUT_S` (180),
`VLLM_ROUTER_SUFFIX_AWARE` (1), `MAX_NUM_SEQS` (24),
`VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS` (120), `SERVED_MODEL_NAME`,
`GROUPED` (0), `AB_MEDIUM` (0). Do **not** set `VLLM_API_KEY` (conflicts with
Together auth).
