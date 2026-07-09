# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused lm_head + argmax ("block16") prototype.

Greedy decode needs only ``argmax_v (hidden @ W_v^T)`` over the 262k vocab, not
the materialized ``[num_logits, vocab]`` logits tensor. Stock vLLM computes the
full logits in ``LogitsProcessor._get_logits`` (an lm_head GEMM that writes
~num_logits * 262144 * 2 bytes to HBM) and then reduces them to an argmax in the
rejection sampler's block kernels. This kernel fuses the GEMM epilogue with a
running argmax so the full logits are never written to / re-read from HBM.

Design (two-stage split-N, CUDA-graph friendly — fixed grid, no atomics):
  stage 1: grid = (M, num_n_blocks). Program (m, b) computes the dot product
           hidden[m] @ W[n]^T for the BLOCK_N vocab rows n in block b (streaming
           K in BLOCK_K chunks) and keeps a running (max_val, argmax_idx) over
           just those BLOCK_N rows. It writes one (val, idx) pair to
           partials[m, b].
  stage 2: grid = (M,). Reduce the num_n_blocks partial pairs to the global
           (max_val, argmax_idx). num_n_blocks is small (262144 / BLOCK_N), so
           this is cheap and also fully static-shaped.

"block16" nods to the reduction block; BLOCK_N is tunable (16 was the challenge
submission's tile; 128/256 is usually better on H100 — the microbench sweeps it).

Softcap composition: Gemma's final-logit softcap c*tanh(x/c) is strictly
increasing, so argmax is invariant under it (this is exactly why
VLLM_WONDERFUL_GREEDY_SKIP_SOFTCAP is lossless). This kernel therefore NEVER
applies the softcap regardless of the flag — the returned argmax id is identical.
It also optionally returns the *raw* max logit (pre-softcap); if a caller needs
the softcapped value for a returned logprob it can apply the scalar tanh to that
one number.

The prototype is bf16/fp16/fp32 (dense weight). Production lm_head is int4
(channel-wise / Marlin) — see the notes at the bottom for the epilogue path;
the two-stage structure is unchanged, only the inner load+dequant differs.

Everything degrades to a pure-torch reference when Triton/CUDA is unavailable so
the correctness microbench runs on a laptop CPU.
"""

from __future__ import annotations

import torch

try:
    from vllm.triton_utils import tl, triton

    _HAS_TRITON = triton is not None and getattr(triton, "jit", None) is not None
except Exception:  # pragma: no cover - CPU-only envs
    _HAS_TRITON = False


# --------------------------------------------------------------------------- #
# Pure-torch reference (ground truth + CPU fallback)
# --------------------------------------------------------------------------- #
def torch_reference_argmax(
    hidden: torch.Tensor,  # [M, K]
    weight: torch.Tensor,  # [N, K]  (lm_head rows, one per vocab id)
    scale: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materializes full logits then argmaxes. Ground truth for correctness."""
    logits = (hidden.float() @ weight.float().T) * scale  # [M, N]
    max_val, argmax_idx = logits.max(dim=-1)
    return argmax_idx.to(torch.int64), max_val.to(torch.float32)


if _HAS_TRITON:

    @triton.jit
    def _stage1_partial_argmax_kernel(
        hidden_ptr,  # [M, K]
        weight_ptr,  # [N, K]
        part_val_ptr,  # [M, num_n_blocks] fp32
        part_idx_ptr,  # [M, num_n_blocks] int32
        M,
        N,
        K,
        stride_hm,
        stride_hk,
        stride_wn,
        stride_wk,
        stride_pm,
        stride_pb,
        scale,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        m = tl.program_id(0)
        b = tl.program_id(1)
        n_start = b * BLOCK_N

        offs_n = n_start + tl.arange(0, BLOCK_N)  # [BLOCK_N]
        n_mask = offs_n < N

        # Running dot accumulator over this block of vocab rows.
        acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = offs_k < K
            # hidden[m, k] : [BLOCK_K]
            h = tl.load(
                hidden_ptr + m * stride_hm + offs_k * stride_hk,
                mask=k_mask,
                other=0.0,
            ).to(tl.float32)
            # weight[n, k] : [BLOCK_N, BLOCK_K]
            w = tl.load(
                weight_ptr
                + offs_n[:, None] * stride_wn
                + offs_k[None, :] * stride_wk,
                mask=n_mask[:, None] & k_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            acc += tl.sum(w * h[None, :], axis=1)

        acc = acc * scale
        acc = tl.where(n_mask, acc, -float("inf"))

        # Local argmax over BLOCK_N.
        local_max = tl.max(acc, axis=0)
        local_arg = tl.argmax(acc, axis=0)  # index within [0, BLOCK_N)
        global_arg = n_start + local_arg

        tl.store(part_val_ptr + m * stride_pm + b * stride_pb, local_max)
        tl.store(part_idx_ptr + m * stride_pm + b * stride_pb, global_arg)

    @triton.jit
    def _stage2_reduce_kernel(
        part_val_ptr,  # [M, NB]
        part_idx_ptr,  # [M, NB]
        out_idx_ptr,  # [M] int64
        out_val_ptr,  # [M] fp32
        M,
        NB,
        stride_pm,
        stride_pb,
        BLOCK_B: tl.constexpr,
    ):
        m = tl.program_id(0)
        offs_b = tl.arange(0, BLOCK_B)
        b_mask = offs_b < NB
        vals = tl.load(
            part_val_ptr + m * stride_pm + offs_b * stride_pb,
            mask=b_mask,
            other=-float("inf"),
        )
        idxs = tl.load(
            part_idx_ptr + m * stride_pm + offs_b * stride_pb,
            mask=b_mask,
            other=0,
        )
        best_b = tl.argmax(vals, axis=0)
        best_val = tl.max(vals, axis=0)
        # gather the vocab id at best_b
        best_idx = tl.sum(tl.where(offs_b == best_b, idxs, 0), axis=0)
        tl.store(out_idx_ptr + m, best_idx.to(tl.int64))
        tl.store(out_val_ptr + m, best_val)


def _next_pow2(x: int) -> int:
    return 1 << (max(1, x - 1)).bit_length()


def fused_lm_head_argmax(
    hidden: torch.Tensor,  # [M, K]
    weight: torch.Tensor,  # [N, K]
    scale: float = 1.0,
    block_n: int = 128,
    block_k: int = 128,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused argmax over the full vocab without materializing [M, N] logits.

    Returns (argmax_id [M] int64, max_val [M] fp32). max_val is the RAW
    (pre-softcap) logit; argmax id is softcap-invariant.

    Falls back to the torch reference when Triton/CUDA is unavailable or shapes
    are unsupported (fail-closed to a correct result).
    """
    M, K = hidden.shape
    N, Kw = weight.shape
    assert Kw == K, f"hidden K={K} != weight K={Kw}"

    if not (_HAS_TRITON and hidden.is_cuda and weight.is_cuda):
        return torch_reference_argmax(hidden, weight, scale)

    num_n_blocks = triton.cdiv(N, block_n)
    part_val = torch.empty((M, num_n_blocks), dtype=torch.float32, device=hidden.device)
    part_idx = torch.empty((M, num_n_blocks), dtype=torch.int32, device=hidden.device)

    _stage1_partial_argmax_kernel[(M, num_n_blocks)](
        hidden,
        weight,
        part_val,
        part_idx,
        M,
        N,
        K,
        hidden.stride(0),
        hidden.stride(1),
        weight.stride(0),
        weight.stride(1),
        part_val.stride(0),
        part_val.stride(1),
        float(scale),
        BLOCK_N=block_n,
        BLOCK_K=block_k,
    )

    out_idx = torch.empty((M,), dtype=torch.int64, device=hidden.device)
    out_val = torch.empty((M,), dtype=torch.float32, device=hidden.device)
    block_b = _next_pow2(num_n_blocks)
    _stage2_reduce_kernel[(M,)](
        part_val,
        part_idx,
        out_idx,
        out_val,
        M,
        num_n_blocks,
        part_val.stride(0),
        part_val.stride(1),
        BLOCK_B=block_b,
    )
    return out_idx, out_val


# --------------------------------------------------------------------------- #
# int4 / Marlin production note
# --------------------------------------------------------------------------- #
# Our production lm_head is int4 (channel-wise, potentially untied). The two-stage
# structure above is unchanged; only the stage-1 inner load changes:
#   * load the packed int4 weight block [BLOCK_N, BLOCK_K/2] (uint8),
#   * unpack to two int4 nibbles, subtract zero-point, multiply by the per-
#     channel (per-N) fp16 scale,
#   * accumulate into `acc` exactly as the bf16 path does.
# This mirrors a Marlin/AWQ dequant epilogue but emits (val, idx) instead of a
# logits row. Because greedy argmax is scale-monotonic PER ROW but the per-N
# scale differs BETWEEN rows, the scale MUST be applied before the cross-N
# argmax (unlike the softcap, which is a shared monotone map and can be skipped).
# The bf16 prototype is the correctness oracle for that kernel.
