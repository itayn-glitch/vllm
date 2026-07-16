"""Compare algebra-preserving FP8 QK conditioning on captured post-RoPE tensors."""

import argparse
import glob
import json
import math
import os
from collections import defaultdict

import numpy as np
import torch


FP8_MAX = 448.0


def quantize_fp8(x: torch.Tensor, granularity: str) -> torch.Tensor:
    if granularity == "tensor":
        dims = tuple(range(x.ndim))
    elif granularity == "head":
        dims = (0, 2)
    elif granularity == "channel":
        dims = (0,)
    else:
        raise ValueError(granularity)
    scale = x.abs().amax(dim=dims, keepdim=True).clamp_min(1e-12) / FP8_MAX
    return (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scale


def quantize_fp8_token_blocks(x: torch.Tensor, block: int = 64) -> torch.Tensor:
    out = torch.empty_like(x)
    for start in range(0, x.shape[0], block):
        out[start : start + block] = quantize_fp8(x[start : start + block], "head")
    return out


def fwht(x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    y = x.reshape(-1, shape[-1])
    width = 1
    while width < shape[-1]:
        y = y.reshape(-1, shape[-1] // (2 * width), 2, width)
        left, right = y[:, :, 0], y[:, :, 1]
        y = torch.stack((left + right, left - right), dim=2).reshape(-1, shape[-1])
        width *= 2
    return (y / math.sqrt(shape[-1])).reshape(shape)


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    length, q_heads, dim = q.shape
    kv_heads = k.shape[1]
    group = q_heads // kv_heads
    mask = torch.arange(length, device=q.device)[None, :] > torch.arange(length, device=q.device)[:, None]
    out = torch.empty_like(q, dtype=torch.float32)
    for head in range(q_heads):
        scores = q[:, head].float() @ k[:, head // group].float().T / math.sqrt(dim)
        scores = 50.0 * torch.tanh(scores / 50.0)
        scores.masked_fill_(mask, float("-inf"))
        out[:, head] = torch.softmax(scores, dim=-1) @ v[:, head // group].float()
    return out


def load_capture(path: str, device: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    data = np.load(path)
    q = torch.from_numpy(data["q"]).to(device).reshape(data["q"].shape[0], -1, 512)
    k = torch.from_numpy(data["k"]).to(device).reshape(data["k"].shape[0], -1, 512)
    v = torch.from_numpy(data["v"]).to(device).reshape(data["v"].shape[0], -1, 512)
    return q, k, v


def layer_name(path: str) -> str:
    return os.path.basename(path).split("__", 1)[1].split(".self_attn", 1)[0]


def prompt_id(path: str) -> int:
    return int(os.path.basename(path).split("__", 1)[0].removeprefix("tool"))


def calibrate(paths: list[str], device: str) -> dict[str, dict[str, torch.Tensor]]:
    accum = defaultdict(lambda: defaultdict(lambda: None))
    counts = defaultdict(int)
    for path in paths:
        q, k, _ = load_capture(path, device)
        layer = layer_name(path)
        group = q.shape[1] // k.shape[1]
        q_grouped = q.reshape(q.shape[0], k.shape[1], group, q.shape[2])
        values = {
            "q_sq": q_grouped.square().sum(dim=(0, 2)),
            "k_sq": k.square().sum(dim=0),
            "k_sum": k.sum(dim=0),
        }
        for name, value in values.items():
            accum[layer][name] = value if accum[layer][name] is None else accum[layer][name] + value
        counts[layer] += q.shape[0]

    result = {}
    for layer, stats in accum.items():
        group = 8
        q_rms = (stats["q_sq"] / (counts[layer] * group)).sqrt().clamp_min(1e-8)
        k_rms = (stats["k_sq"] / counts[layer]).sqrt().clamp_min(1e-8)
        reciprocal = (k_rms / q_rms).sqrt().clamp(0.125, 8.0)
        half = reciprocal.shape[-1] // 2
        paired = (reciprocal[:, :half] * reciprocal[:, half:]).sqrt()
        result[layer] = {
            "k_center": stats["k_sum"] / counts[layer],
            "reciprocal": torch.cat((paired, paired), dim=-1),
        }
    return result


def evaluate_capture(
    path: str, calibration: dict[str, dict[str, torch.Tensor]], device: str
) -> dict[str, float]:
    q, k, v = load_capture(path, device)
    layer = layer_name(path)
    group = q.shape[1] // k.shape[1]
    v8 = quantize_fp8(v, "tensor")
    oracle = attention(q, k, v8)
    oracle_norm = oracle.norm().clamp_min(1e-12)
    center = calibration[layer]["k_center"]
    reciprocal_k = calibration[layer]["reciprocal"]
    reciprocal_q = reciprocal_k.repeat_interleave(group, dim=0)

    arms = {
        "bf16": (q.bfloat16().float(), k.bfloat16().float()),
        "fp8_tensor": (quantize_fp8(q, "tensor"), quantize_fp8(k, "tensor")),
        "fp8_head": (quantize_fp8(q, "head"), quantize_fp8(k, "head")),
        "fp8_block64": (quantize_fp8_token_blocks(q), quantize_fp8_token_blocks(k)),
        "k_center": (quantize_fp8(q, "tensor"), quantize_fp8(k - center, "tensor")),
        "reciprocal": (
            quantize_fp8(q * reciprocal_q, "tensor"),
            quantize_fp8(k / reciprocal_k, "tensor"),
        ),
        "center_reciprocal": (
            quantize_fp8(q * reciprocal_q, "tensor"),
            quantize_fp8((k - center) / reciprocal_k, "tensor"),
        ),
        "hadamard": (quantize_fp8(fwht(q), "tensor"), quantize_fp8(fwht(k), "tensor")),
        "channel_ceiling": (quantize_fp8(q, "channel"), quantize_fp8(k, "channel")),
    }
    return {
        name: float((attention(q_arm, k_arm, v8) - oracle).norm() / oracle_norm)
        for name, (q_arm, k_arm) in arms.items()
    }


def adversarial(device: str) -> dict[str, float]:
    generator = torch.Generator(device=device).manual_seed(20260716)
    q = torch.randn(128, 32, 512, generator=generator, device=device)
    k = torch.randn(128, 4, 512, generator=generator, device=device)
    v = torch.randn(128, 4, 512, generator=generator, device=device)
    q[:, :, :8] *= 8
    k[:, :, :8] *= 8
    k[:4] *= 4
    v[:4] *= 4
    center = k.mean(dim=0)
    reciprocal = torch.ones(4, 512, device=device)
    q_rms = q.reshape(128, 4, 8, 512).square().mean(dim=(0, 2)).sqrt()
    k_rms = k.square().mean(dim=0).sqrt()
    reciprocal = (k_rms / q_rms).sqrt().clamp(0.125, 8.0)
    half = 256
    paired = (reciprocal[:, :half] * reciprocal[:, half:]).sqrt()
    reciprocal = torch.cat((paired, paired), dim=-1)
    calibration = {"synthetic": {"k_center": center, "reciprocal": reciprocal}}
    path = "/tmp/fp8-attn-adversarial.npz"
    np.savez(path, q=q.cpu().numpy().reshape(128, -1), k=k.cpu().numpy().reshape(128, -1), v=v.cpu().numpy().reshape(128, -1))
    renamed = path.replace("fp8-attn-adversarial.npz", "tool0__synthetic.self_attn.npz")
    os.replace(path, renamed)
    try:
        return evaluate_capture(renamed, calibration, device)
    finally:
        os.remove(renamed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("capture_dir")
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    paths = sorted(glob.glob(os.path.join(args.capture_dir, "*.npz")))
    calibration_paths = [path for path in paths if prompt_id(path) < 4]
    evaluation_paths = [path for path in paths if prompt_id(path) >= 4]
    calibration = calibrate(calibration_paths, args.device)
    rows = []
    for split, split_paths in (("calibration", calibration_paths), ("evaluation", evaluation_paths)):
        for path in split_paths:
            metrics = evaluate_capture(path, calibration, args.device)
            rows.append({"split": split, "capture": os.path.basename(path), "layer": layer_name(path), **metrics})
            print(split, os.path.basename(path), metrics)

    summary = {}
    for split in ("calibration", "evaluation"):
        split_rows = [row for row in rows if row["split"] == split]
        summary[split] = {
            key: {
                "mean_rel_l2": float(np.mean([row[key] for row in split_rows])),
                "max_rel_l2": float(np.max([row[key] for row in split_rows])),
            }
            for key in split_rows[0]
            if key not in {"split", "capture", "layer"}
        }

    result = {
        "calibration_prompts": [0, 1, 2, 3],
        "evaluation_prompts": [4, 5, 6, 7],
        "softcap": 50.0,
        "summary": summary,
        "adversarial": adversarial(args.device),
        "rows": rows,
    }
    with open(args.output, "w", encoding="utf-8") as output:
        json.dump(result, output, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
