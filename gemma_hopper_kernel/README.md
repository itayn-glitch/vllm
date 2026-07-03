# Gemma4 bespoke Hopper attention kernel — parity-validation harness

This is the correctness safety net for the bespoke head-512 paged-KV Hopper
attention kernel (blueprint: `.cache/gemma-bespoke-hopper-kernel-design.md`).
Every milestone M1–M8 gates against it. The **golden side is validated and
working**; the **new-kernel side is a stub you wire up**.

## Files
- `parity_harness.py` — input generator + golden runner + diff + token-exact scaffold.

## What it does
1. **Fixed inputs** at the real Gemma4 global-layer shapes: head_dim=512,
   4 KV heads, GQA×8 → 32 q-heads, paged `block_size=16`, fp8_e4m3 KV cache,
   causal, logit softcap=50. Grid: q∈{1,5,8} × KV∈{2k,9k,32k}.
2. **Golden** = current Triton `unified_attention` small-q-3D path
   (`VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D=1`, ROWS=80, 16 segments,
   `KVQuantMode.FP8_PER_TENSOR`). Query is bf16, K/V fp8 dequantized to bf16
   in-kernel (matches the promoted bf16-mma path).
3. **Diff** at fp32: max-abs / rel-err + `allclose` (rtol 1e-2, atol 2e-2 — the
   bar per blueprint §5.5: online-softmax math is identical, diffs are only FMA
   ordering + fp8/bf16 rounding).
4. **Token-exact greedy scaffold** (`greedy_token_stream_compare`) for the M7
   end-to-end gate — feed two greedy logits streams (Triton vs new kernel).

## How the engineer uses it
```bash
# On the H100 box (env below). Golden set is already generated at
#   /opt/dlami/nvme/gbench/hopper-runway-parity/golden/  (9/9 cases, validated).
# Regenerate if needed:
python parity_harness.py golden --out ./golden

# 1) Wire your kernel into run_candidate() (see its docstring: build the
#    paged-TMA descriptor once at init, call your _vllm_fa_gemma_C op).
# 2) Diff candidate vs golden across the whole grid:
python parity_harness.py diff --golden ./golden
```
`run_candidate()` currently raises `NotImplementedError` with a TODO showing the
expected custom-op call shape and the milestone wiring order (M1 dense → M2 paged
cp.async → M3 paged-TMA → M4 16-seg split → M5 fp8/softcap → M6 sliding/head-256
→ M7 verify/GQA → M8 e2e).

## Running on the box (verified working)
The promoted overlay venv needs `libcupti.so.13` on `LD_LIBRARY_PATH` (its own
`nvidia/*/lib` dirs plus a sibling venv's `nvidia/cu13/lib`). Use a FREE GPU
(GPU0 is the block-fusion baseline — do not use it):
```bash
OV=/opt/dlami/nvme/gemma-latency-lab/fork-endpoint-runner/run_20260701T170841Z_grouped_overlay
SP="$OV/venv/lib/python3.10/site-packages"
CU13=/opt/dlami/nvme/text-classification-gpu5/gemma-dflash/venv/lib/python3.10/site-packages/nvidia/cu13/lib
export LD_LIBRARY_PATH="$(ls -d $SP/nvidia/*/lib|tr '\n' ':')$CU13:$LD_LIBRARY_PATH"
export CUDA_VISIBLE_DEVICES=1   # any free GPU 1–7
export VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D=1 VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS=80
"$OV/venv/bin/python" parity_harness.py golden --out ./golden
```

## Shape/gate notes
- 3D small-q gate needs `num_query_tokens ≤ ROWS(80)`; the harness auto-picks
  `num_seqs = min(16, 80 // q_len)` (q=1→16 seqs decode, q=5→16, q=8→10).
- q=1 uses the decode 3D path (`num_seqs ≤ seq_threshold_3D`), not small-q-3D
  (which requires q>1) — both land on the 16-segment 3D grid.
