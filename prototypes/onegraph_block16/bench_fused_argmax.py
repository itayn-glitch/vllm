# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness + perf microbench for the fused lm_head-argmax (block16) kernel.

Runs anywhere:
  * No CUDA -> tiny-shape correctness check against the torch reference (CPU).
  * CUDA    -> real-shape correctness + timing vs materialize-then-argmax, and a
               BLOCK_N sweep.

Usage:
  python bench_fused_argmax.py                # auto (CPU tiny or GPU real)
  python bench_fused_argmax.py --vocab 262144 --hidden 2560 --m 5 --dtype bf16
  python bench_fused_argmax.py --sweep

Correctness note (bf16 near-ties): on real bf16 weights, argmax near-ties
(0.0000-margin) can disagree between the fused fp32-accumulate path and a bf16
materialize-then-argmax reference. That is a tie-flip, not a bug (the challenge's
kenyan-duma finding). We therefore report both exact-match and "match OR
within-eps-of-max" (top-2 margin) so a tie doesn't read as a failure.
"""

from __future__ import annotations

import argparse
import time

import torch

try:
    # Prefer the in-tree kernel (single source of truth) when vLLM is installed
    # (e.g. on the H100 box). Falls back to the self-contained local copy so the
    # bench also runs on a laptop without vLLM.
    from vllm.model_executor.layers.fused_lm_head_argmax import (
        fused_lm_head_argmax,
        torch_reference_argmax,
    )
except Exception:
    from fused_lm_head_argmax import fused_lm_head_argmax, torch_reference_argmax

_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def _classify(idx_a, idx_b, logits_max, hidden, weight, scale, eps=1e-4):
    """Return (exact_frac, tie_tolerant_frac, n_hard_mismatch)."""
    exact = (idx_a == idx_b)
    exact_frac = exact.float().mean().item()
    if exact_frac == 1.0:
        return exact_frac, 1.0, 0
    # For mismatches, check whether the two candidates are within eps in the
    # reference logit space (a bf16 near-tie), not a real error.
    ref = (hidden.float() @ weight.float().T) * scale
    hard = 0
    for m in torch.nonzero(~exact, as_tuple=False).flatten().tolist():
        la = ref[m, idx_a[m]]
        lb = ref[m, idx_b[m]]
        if (la - lb).abs() > eps * max(1.0, lb.abs().item()):
            hard += 1
    tie_tol = 1.0 - hard / idx_a.numel()
    return exact_frac, tie_tol, hard


def _time(fn, iters=50, warmup=10):
    for _ in range(warmup):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / iters * 1e3  # ms


def run(vocab, hidden_dim, m, dtype_str, block_n, block_k, seed=0):
    torch.manual_seed(seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = _DTYPES[dtype_str]
    hidden = torch.randn(m, hidden_dim, device=dev, dtype=dt)
    weight = torch.randn(vocab, hidden_dim, device=dev, dtype=dt) / (hidden_dim**0.5)
    scale = 1.0

    ref_idx, ref_val = torch_reference_argmax(hidden, weight, scale)
    fused_idx, fused_val = fused_lm_head_argmax(
        hidden, weight, scale, block_n=block_n, block_k=block_k
    )
    exact, tie_tol, hard = _classify(
        fused_idx.cpu(), ref_idx.cpu(), ref_val, hidden, weight, scale
    )
    print(
        f"[correctness] M={m} vocab={vocab} hidden={hidden_dim} dtype={dtype_str} "
        f"BLOCK_N={block_n}: exact={exact:.3f} tie_tolerant={tie_tol:.3f} "
        f"hard_mismatch={hard}"
    )

    if dev == "cuda":
        def ref_fn():
            logits = (hidden.float() @ weight.float().T) * scale
            return logits.max(dim=-1)

        def fused_fn():
            return fused_lm_head_argmax(hidden, weight, scale, block_n, block_k)

        # HBM traffic saved: reference writes M*vocab fp-logits to HBM + reads
        # them back for the reduction; fused writes only M*num_blocks partials.
        materialized_mb = m * vocab * 2 / 1e6
        t_ref = _time(ref_fn)
        t_fused = _time(fused_fn)
        print(
            f"[perf] materialize+argmax={t_ref:.4f}ms  fused={t_fused:.4f}ms  "
            f"speedup={t_ref / t_fused:.2f}x  "
            f"(avoided ~{materialized_mb:.1f}MB logits materialization/step)"
        )
    return exact, tie_tol, hard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab", type=int, default=262144)
    ap.add_argument("--hidden", type=int, default=2560)
    ap.add_argument("--m", type=int, default=5, help="num_logits (num_reqs*(K+1))")
    ap.add_argument("--dtype", choices=list(_DTYPES), default="bf16")
    ap.add_argument("--block-n", type=int, default=128)
    ap.add_argument("--block-k", type=int, default=128)
    ap.add_argument("--sweep", action="store_true")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        # CPU: shrink to a tiny shape so the correctness path is fast & exact.
        print("[env] no CUDA -> tiny-shape CPU correctness check "
              "(fused falls back to torch reference; validates the harness)")
        run(vocab=512, hidden_dim=64, m=4, dtype_str="fp32",
            block_n=32, block_k=32)
        return

    if args.sweep:
        for bn in (16, 32, 64, 128, 256, 512):
            run(args.vocab, args.hidden, args.m, args.dtype, bn, args.block_k)
    else:
        run(args.vocab, args.hidden, args.m, args.dtype, args.block_n, args.block_k)


if __name__ == "__main__":
    main()
