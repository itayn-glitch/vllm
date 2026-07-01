# SPDX-License-Identifier: Apache-2.0
"""Direct Gemma4 FP8 paged-decode harness for Triton unified attention.

This is intentionally below the serving graph. It holds Gemma4 attention shapes
fixed and times the backend kernel path directly so endpoint work can be gated
on route/counter evidence instead of broad A/B guesses.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
from dataclasses import asdict, dataclass
from typing import Iterable

import torch

from vllm.platforms import current_platform
from vllm.v1.attention.ops.triton_unified_attention import unified_attention
from vllm.v1.kv_cache_interface import KVQuantMode


@dataclass
class DecodeCase:
    batch: int
    seq_len: int
    segments: int
    num_stages: int | None
    num_warps: int | None
    use_3d_expected: bool
    ms_avg: float
    ms_p50: float
    ms_p95: float


def _csv_ints(value: str) -> list[int]:
    return [int(part) for part in value.split(",") if part]


def _csv_optional_ints(value: str) -> list[int | None]:
    values: list[int | None] = []
    for part in value.split(","):
        if not part or part == "none":
            values.append(None)
        else:
            values.append(int(part))
    return values


def _percentile(values: list[float], q: float) -> float:
    if not values:
        raise ValueError("percentile requires at least one value")
    index = min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))
    return sorted(values)[index]


def _build_block_table(batch: int, seq_len: int, block_size: int) -> torch.Tensor:
    blocks_per_seq = math.ceil(seq_len / block_size)
    table = torch.arange(
        batch * blocks_per_seq, dtype=torch.int32, device="cuda"
    ).reshape(batch, blocks_per_seq)
    return table


def _run_case(
    *,
    batch: int,
    seq_len: int,
    segments: int,
    num_stages: int | None,
    num_warps: int | None,
    warmup: int,
    iters: int,
    seed: int,
) -> DecodeCase:
    torch.manual_seed(seed)
    hq = 32
    hk = 16
    head_size = 256
    block_size = 16
    blocks_per_seq = math.ceil(seq_len / block_size)
    total_blocks = batch * blocks_per_seq
    fp8_dtype = current_platform.fp8_dtype()

    q = torch.randn(
        (batch, hq, head_size), device="cuda", dtype=torch.float16
    )
    k = torch.randn(
        (total_blocks, block_size, hk, head_size),
        device="cuda",
        dtype=torch.float16,
    ).to(fp8_dtype)
    v = torch.randn_like(k, dtype=torch.float16).to(fp8_dtype)
    out = torch.empty_like(q)

    cu_seqlens_q = torch.arange(
        0, batch + 1, dtype=torch.int32, device="cuda"
    )
    seqused_k = torch.full((batch,), seq_len, dtype=torch.int32, device="cuda")
    block_table = _build_block_table(batch, seq_len, block_size)
    k_descale = torch.ones((batch, hk), dtype=torch.float32, device="cuda")
    v_descale = torch.ones((batch, hk), dtype=torch.float32, device="cuda")

    seq_threshold_3d = 8
    softmax_segm_output = torch.empty(
        (seq_threshold_3d, hq, segments, head_size),
        dtype=torch.float32,
        device="cuda",
    )
    softmax_segm_max = torch.empty(
        (seq_threshold_3d, hq, segments), dtype=torch.float32, device="cuda"
    )
    softmax_segm_expsum = torch.empty_like(softmax_segm_max)

    def launch() -> None:
        unified_attention(
            q=q,
            k=k,
            v=v,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=1,
            seqused_k=seqused_k,
            max_seqlen_k=seq_len,
            softmax_scale=head_size**-0.5,
            causal=True,
            window_size=(-1, -1),
            block_table=block_table,
            softcap=0.0,
            q_descale=None,
            k_descale=k_descale,
            v_descale=v_descale,
            seq_threshold_3D=seq_threshold_3d,
            num_par_softmax_segments=segments,
            softmax_segm_output=softmax_segm_output,
            softmax_segm_max=softmax_segm_max,
            softmax_segm_expsum=softmax_segm_expsum,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
            decode_num_stages=num_stages,
            decode_num_warps=num_warps,
        )

    for _ in range(warmup):
        launch()
    torch.cuda.synchronize()

    timings: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        start.record()
        launch()
        end.record()
        end.synchronize()
        timings.append(start.elapsed_time(end))

    return DecodeCase(
        batch=batch,
        seq_len=seq_len,
        segments=segments,
        num_stages=num_stages,
        num_warps=num_warps,
        use_3d_expected=batch <= seq_threshold_3d,
        ms_avg=sum(timings) / len(timings),
        ms_p50=_percentile(timings, 0.50),
        ms_p95=_percentile(timings, 0.95),
    )


def _case_iter(args: argparse.Namespace) -> Iterable[tuple[int, int, int | None, int | None]]:
    return itertools.product(args.batches, args.segments, args.num_stages, args.num_warps)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batches", type=_csv_ints, default=[4, 8, 15])
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--segments", type=_csv_ints, default=[16])
    parser.add_argument("--num-stages", type=_csv_optional_ints, default=[None])
    parser.add_argument("--num-warps", type=_csv_optional_ints, default=[None])
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Gemma4 decode harness")

    os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "1")
    cases = [
        _run_case(
            batch=batch,
            seq_len=args.seq_len,
            segments=segments,
            num_stages=num_stages,
            num_warps=num_warps,
            warmup=args.warmup,
            iters=args.iters,
            seed=args.seed,
        )
        for batch, segments, num_stages, num_warps in _case_iter(args)
    ]
    payload = {
        "shape": {
            "hq": 32,
            "hk": 16,
            "head_size": 256,
            "block_size": 16,
            "seq_len": args.seq_len,
            "kv_quant_mode": "FP8_PER_TENSOR",
        },
        "cases": [asdict(case) for case in cases],
    }
    text = json.dumps(payload, indent=2, sort_keys=True)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            f.write(text)
            f.write("\n")


if __name__ == "__main__":
    main()
