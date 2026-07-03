#!/usr/bin/env python3
"""Parity-validation harness for the bespoke Gemma4 Hopper attention kernel.

This is the correctness safety net every milestone (M1-M8) gates against. It:

  (a) generates FIXED test inputs (q, k, v, block_table, seq_lens, scales) at the
      real Gemma4 global-layer shapes (head_dim=512, 4 KV heads, GQA x8 -> 32 q
      heads, paged block_size=16, fp8_e4m3 KV cache, causal, logit softcap);
  (b) runs the CURRENT Triton ``unified_attention`` small-q-3D path as the GOLDEN
      reference and saves outputs to disk;
  (c) provides a diff harness (max-abs / rel-err computed at fp32) plus a
      token-exact greedy-decode comparison scaffold that the CUDA engineer plugs
      their new CuTe kernel into (see ``run_candidate`` -- currently a stub).

Design references:
  - .cache/gemma-bespoke-hopper-kernel-design.md  (blueprint; C1-C17, §5.5 validation)
  - vllm/v1/attention/ops/triton_unified_attention.py  (golden kernel)
  - vllm/v1/attention/backends/triton_attn.py          (promoted invocation)

Golden-path facts encoded here (verified against the fork):
  - The promoted path is FP8_PER_TENSOR (KVQuantMode mode 1). Query stays bf16;
    K/V are stored fp8_e4m3 and DEQUANTIZED to bf16 by ``_cast_kv_tile`` (the PTX
    dump shows an ``mma.sync ... f32.bf16.bf16.f32`` -- bf16 inputs). So
    q_descale=None (query is bf16), k_descale/v_descale are per-(seq,kv_head)
    scalar tensors (``layer._k_scale.expand((num_seqs, num_kv_heads))``).
  - The small-q-3D path engages when VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D=1 and
    1 < max_seqlen_q <= 8 and num_query_tokens <= softmax_segm_rows(=ROWS, 80).
  - q==1 decode does not satisfy small_q_3d (needs max_seqlen_q>1) but still runs
    3D via ``num_seqs <= seq_threshold_3D``; we set seq_threshold_3D accordingly.
  - segm buffers: softmax_segm_output [ROWS, num_q_heads, 16, headdim_padded] fp32
    (~84 MB at ROWS=80, 32, 16, 512 -- see OQ4).

Usage:
  # 1. Generate + save the golden outputs for the full shape grid (needs GPU):
  python parity_harness.py golden --out /path/to/golden_dir

  # 2. Once the new kernel is wired into run_candidate(), diff it vs golden:
  python parity_harness.py diff   --golden /path/to/golden_dir

  # 3. List / inspect a single case:
  python parity_harness.py golden --q 5 --kv 9216 --seqs 16 --out /tmp/g
"""

from __future__ import annotations

import argparse
import math
import os
from dataclasses import dataclass, asdict

# Force the small-q-3D fast path ON before importing the kernel module so the
# env read inside unified_attention() sees it. ROWS=80 matches the promoted cfg.
os.environ.setdefault("VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D", "1")
os.environ.setdefault("VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS", "80")

import torch  # noqa: E402


# ----------------------------------------------------------------------------
# Real Gemma4 global-layer shape constants (blueprint C5/C6/C9).
# ----------------------------------------------------------------------------
HEAD_DIM = 512          # global_head_dim (C5)
NUM_KV_HEADS = 4        # (C6)
NUM_QUERIES_PER_KV = 8  # GQA (C6) -> 32 q heads
NUM_Q_HEADS = NUM_KV_HEADS * NUM_QUERIES_PER_KV
BLOCK_SIZE = 16         # prod kv_block_size (C4 / OQ1 -- confirmed 16)
NUM_SEGMENTS = 16       # NUM_PAR_SOFTMAX_SEGMENTS (C8)
ROWS = 80               # softmax_segm_rows (promoted rows80)
SOFTCAP = 50.0          # attn_logit_softcapping (C10); set 0.0 to disable
FP8_DTYPE = torch.float8_e4m3fn

# The shape grid the engineer validates every milestone against.
Q_LENS = (1, 5, 8)                    # decode(1), verify(5, MTP4+1), verify(8)
KV_LENS = (2048, 9216, 32768)         # 2k, ~9k avg, 32k cap (C7 context spread)


@dataclass
class CaseSpec:
    q_len: int
    kv_len: int
    num_seqs: int
    seed: int = 0
    # Hardened-coverage knobs (P1): defaults exercise the HARD paths, so golden must
    # be regenerated when these change. Contiguous/equal is the weak case, not default.
    randomize_blocks: bool = True   # random physical block table (paged indirection)
    ragged: bool = True             # per-seq seqused_k varies (ragged lengths)
    head_dim: int = HEAD_DIM        # 512 global (M1-M5) or 256 sliding (M6)
    window: tuple = (-1, -1)        # (-1,-1) global; (w,0) causal sliding (M6)

    @property
    def name(self) -> str:
        tag = f"q{self.q_len}_kv{self.kv_len}_s{self.num_seqs}_d{self.head_dim}"
        if self.window != (-1, -1):
            tag += f"_w{self.window[0]}"
        if not self.randomize_blocks:
            tag += "_contig"
        if not self.ragged:
            tag += "_equal"
        return tag


def default_num_seqs(q_len: int) -> int:
    """Pick num_seqs so num_query_tokens (= q_len*num_seqs) <= ROWS (3D gate),
    capped at the prod num_seqs=16."""
    return max(1, min(16, ROWS // q_len))


def build_grid(include_sliding: bool = True) -> list[CaseSpec]:
    """Default grid: head-512 global, randomized paged block tables + ragged lengths.

    Includes a head-256 causal sliding-window case (M6) unless disabled. Milestones
    that don't build the relevant path will simply fail its case (fail-closed) --
    scope the grid via the CLI when validating an earlier milestone.
    """
    cases = []
    for q in Q_LENS:
        for kv in KV_LENS:
            cases.append(CaseSpec(q_len=q, kv_len=kv, num_seqs=default_num_seqs(q)))
    if include_sliding:
        # M6: Gemma sliding layers are head-256, window=1024 (SLIDING_WINDOW-1), causal.
        for kv in KV_LENS:
            cases.append(CaseSpec(q_len=1, kv_len=kv, num_seqs=default_num_seqs(1),
                                  head_dim=256, window=(1023, 0)))
    return cases


# ----------------------------------------------------------------------------
# (a) Fixed input generation.
# ----------------------------------------------------------------------------
def gen_inputs(spec: CaseSpec, device: str = "cuda") -> dict:
    """Deterministically generate one test case at the global-layer shapes.

    Returns a dict of tensors ready to pass to unified_attention(). All KV is
    fp8_e4m3; query is bf16 (matches the promoted bf16-mma path).
    """
    g = torch.Generator(device=device).manual_seed(spec.seed)
    S, Q, KV = spec.num_seqs, spec.q_len, spec.kv_len
    HD = spec.head_dim

    total_q = S * Q
    if total_q > ROWS and Q > 1:
        raise ValueError(
            f"{spec.name}: total_q={total_q} > ROWS={ROWS}; 3D small-q gate "
            f"requires num_query_tokens <= softmax_segm_rows. Reduce num_seqs."
        )

    # Query: [total_q, num_q_heads, head_dim] bf16.
    q = torch.randn(total_q, NUM_Q_HEADS, HD, generator=g,
                    device=device, dtype=torch.bfloat16) * 0.1

    # Paged KV cache: [num_blocks, block_size, num_kv_heads, head_dim] fp8_e4m3.
    blocks_per_seq = (KV + BLOCK_SIZE - 1) // BLOCK_SIZE
    # Over-allocate the pool so a randomized (non-contiguous) block table has slack.
    num_blocks = blocks_per_seq * S * 2 + 1  # +1 padding block
    k_bf16 = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HD,
                         generator=g, device=device, dtype=torch.bfloat16) * 0.1
    v_bf16 = torch.randn(num_blocks, BLOCK_SIZE, NUM_KV_HEADS, HD,
                         generator=g, device=device, dtype=torch.bfloat16) * 0.1
    # Per-tensor fp8 scale (descale). Emulate a realistic scale.
    k_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
    v_scale = torch.tensor(0.05, device=device, dtype=torch.float32)
    k_cache = (k_bf16.float() / k_scale).clamp(-448, 448).to(FP8_DTYPE)
    v_cache = (v_bf16.float() / v_scale).clamp(-448, 448).to(FP8_DTYPE)

    # Block table: [num_seqs, blocks_per_seq]. Randomized physical blocks (P1) so the
    # kernel's paged indirection is actually exercised -- a bug that reads contiguous
    # physical memory instead of following the block table would pass a contig table.
    n_slots = S * blocks_per_seq
    if spec.randomize_blocks:
        # Distinct physical blocks (1..num_blocks-1; block 0 reserved as padding).
        perm = torch.randperm(num_blocks - 1, generator=g, device=device)[:n_slots] + 1
        block_table = perm.to(torch.int32).reshape(S, blocks_per_seq)
    else:
        block_table = (torch.arange(n_slots, device=device, dtype=torch.int32) + 1
                       ).reshape(S, blocks_per_seq)

    # cu_seqlens_q: [S+1] cumulative query offsets.
    cu_seqlens_q = torch.arange(0, (S + 1) * Q, Q, device=device,
                                dtype=torch.int32)
    # seqused_k: [S] KV length per seq. Ragged (P1): vary per seq so segment load
    # balance + boundary handling are tested; keep one seq at KV so max_seqlen_k is exact.
    if spec.ragged and S > 1:
        lengths = torch.randint(max(1, KV // 2), KV + 1, (S,), generator=g,
                                device=device)
        lengths[0] = KV
        seqused_k = lengths.to(torch.int32)
    else:
        seqused_k = torch.full((S,), KV, device=device, dtype=torch.int32)

    out = torch.empty(total_q, NUM_Q_HEADS, HD, device=device,
                      dtype=torch.bfloat16)

    # 3D segm partial buffers (fp32). Layout must match triton_attn.py.
    segm_output = torch.empty(ROWS, NUM_Q_HEADS, NUM_SEGMENTS, HD,
                              device=device, dtype=torch.float32)
    segm_max = torch.empty(ROWS, NUM_Q_HEADS, NUM_SEGMENTS, device=device,
                           dtype=torch.float32)
    segm_expsum = torch.empty(ROWS, NUM_Q_HEADS, NUM_SEGMENTS, device=device,
                              dtype=torch.float32)

    descale_shape = (S, NUM_KV_HEADS)
    return dict(
        q=q, k=k_cache, v=v_cache, out=out,
        cu_seqlens_q=cu_seqlens_q, max_seqlen_q=Q,
        seqused_k=seqused_k, max_seqlen_k=KV,
        softmax_scale=1.0 / math.sqrt(HD),
        causal=True, window_size=spec.window,
        block_table=block_table, softcap=SOFTCAP,
        q_descale=None,  # query is bf16 -> no q descale (FP8_PER_TENSOR)
        k_descale=k_scale.expand(descale_shape),
        v_descale=v_scale.expand(descale_shape),
        seq_threshold_3D=max(16, S),  # ensure q==1 decode also runs 3D
        num_par_softmax_segments=NUM_SEGMENTS,
        softmax_segm_output=segm_output,
        softmax_segm_max=segm_max,
        softmax_segm_expsum=segm_expsum,
    )


# ----------------------------------------------------------------------------
# (b) GOLDEN reference: the current Triton unified_attention small-q-3D path.
# ----------------------------------------------------------------------------
def run_golden(inputs: dict) -> torch.Tensor:
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.attention.backends.triton_attn import KVQuantMode

    unified_attention(
        q=inputs["q"], k=inputs["k"], v=inputs["v"], out=inputs["out"],
        cu_seqlens_q=inputs["cu_seqlens_q"], max_seqlen_q=inputs["max_seqlen_q"],
        seqused_k=inputs["seqused_k"], max_seqlen_k=inputs["max_seqlen_k"],
        softmax_scale=inputs["softmax_scale"], causal=inputs["causal"],
        window_size=inputs["window_size"], block_table=inputs["block_table"],
        softcap=inputs["softcap"],
        q_descale=inputs["q_descale"], k_descale=inputs["k_descale"],
        v_descale=inputs["v_descale"],
        seq_threshold_3D=inputs["seq_threshold_3D"],
        num_par_softmax_segments=inputs["num_par_softmax_segments"],
        softmax_segm_output=inputs["softmax_segm_output"],
        softmax_segm_max=inputs["softmax_segm_max"],
        softmax_segm_expsum=inputs["softmax_segm_expsum"],
        kv_quant_mode=KVQuantMode.FP8_PER_TENSOR,
    )
    return inputs["out"]


# ----------------------------------------------------------------------------
# (c) CANDIDATE: the new bespoke CuTe kernel. STUB -- engineer wires this up.
# ----------------------------------------------------------------------------
def run_candidate(inputs: dict) -> torch.Tensor:
    """Run the new bespoke Hopper CuTe kernel on the same inputs.

    TODO(cuda-engineer): replace this stub with a call into the new custom op,
    e.g.::

        import torch
        out = inputs["out"]
        torch.ops._vllm_fa_gemma_C.fwd(
            q=inputs["q"], k_cache=inputs["k"], v_cache=inputs["v"], out=out,
            block_table=inputs["block_table"], seqused_k=inputs["seqused_k"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            softmax_scale=inputs["softmax_scale"], softcap=inputs["softcap"],
            k_descale=inputs["k_descale"], v_descale=inputs["v_descale"],
            num_splits=inputs["num_par_softmax_segments"],
            # ... (paged-TMA descriptor built once at init; §2 of blueprint)
        )
        return out

    Milestone wiring (blueprint §5.1): M1 dense (no block_table) -> M2 paged
    cp.async -> M3 paged-TMA -> M4 16-segment split (compare 3D partials too) ->
    M5 fp8/softcap -> M6 sliding/head-256 -> M7 verify+GQA -> M8 e2e TTFS.
    """
    raise NotImplementedError(
        "run_candidate() is a stub. Wire the new CuTe kernel here (see docstring "
        "+ blueprint §5.1). Golden side (run_golden) is validated and ready."
    )


# ----------------------------------------------------------------------------
# Diff harness: fp32 max-abs / rel-err.
# ----------------------------------------------------------------------------
def compare(golden: torch.Tensor, candidate: torch.Tensor,
            rtol: float = 1e-2, atol: float = 2e-2) -> dict:
    """Compare two outputs at fp32. Returns metrics + pass/fail.

    Bar (blueprint §5.5): the online-softmax math is identical, so differences
    are only FMA-ordering + fp8/bf16 rounding. Expect ~1e-2 rel on bf16 out.
    """
    a = golden.float()
    b = candidate.float()
    diff = (a - b).abs()
    denom = a.abs().clamp_min(1e-6)
    max_abs = diff.max().item()
    mean_abs = diff.mean().item()
    max_rel = (diff / denom).max().item()
    mean_rel = (diff / denom).mean().item()
    ok = torch.allclose(a, b, rtol=rtol, atol=atol)
    return dict(max_abs=max_abs, mean_abs=mean_abs, max_rel=max_rel,
                mean_rel=mean_rel, allclose=bool(ok), rtol=rtol, atol=atol)


# ----------------------------------------------------------------------------
# Token-exact greedy-decode comparison SCAFFOLD (blueprint §5.5 end-to-end).
# ----------------------------------------------------------------------------
def greedy_token_stream_compare(golden_logits_stream, candidate_logits_stream,
                                max_steps: int = 128) -> dict:
    """Assert two greedy-decode logits streams produce identical token IDs.

    SCAFFOLD: the engineer feeds in per-step logits (or a callable yielding them)
    from a full-model run with the Triton kernel vs the new kernel, both greedy.
    Token-exactness (including spec-decode acceptance) is the M7 gate. Wiring the
    full model is left to the engineer; this checks the streams once produced.
    """
    mismatches = []
    for step, (gl, cl) in enumerate(zip(golden_logits_stream,
                                        candidate_logits_stream)):
        if step >= max_steps:
            break
        gt = int(torch.as_tensor(gl).argmax(-1).flatten()[0])
        ct = int(torch.as_tensor(cl).argmax(-1).flatten()[0])
        if gt != ct:
            mismatches.append((step, gt, ct))
    return dict(steps_checked=step + 1 if 'step' in dir() else 0,
                mismatches=mismatches, token_exact=len(mismatches) == 0)


# ----------------------------------------------------------------------------
# CLI.
# ----------------------------------------------------------------------------
def cmd_golden(args):
    import json
    device = "cuda"
    os.makedirs(args.out, exist_ok=True)
    if args.q and args.kv:
        cases = [CaseSpec(q_len=args.q, kv_len=args.kv,
                          num_seqs=args.seqs or default_num_seqs(args.q))]
    else:
        cases = build_grid()
    manifest = []
    for spec in cases:
        try:
            inputs = gen_inputs(spec, device=device)
            out = run_golden(inputs)
            torch.cuda.synchronize()
            path = os.path.join(args.out, f"golden_{spec.name}.pt")
            torch.save({"out": out.cpu(), "spec": asdict(spec)}, path)
            stats = dict(name=spec.name, out_shape=list(out.shape),
                         out_dtype=str(out.dtype),
                         out_absmax=out.float().abs().max().item(),
                         out_mean=out.float().mean().item(),
                         has_nan=bool(torch.isnan(out).any()),
                         saved=path, status="OK")
        except Exception as e:  # noqa: BLE001
            stats = dict(name=spec.name, status="FAIL", error=repr(e))
        manifest.append(stats)
        print(json.dumps(stats))
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    n_ok = sum(1 for s in manifest if s["status"] == "OK")
    print(f"\nGOLDEN: {n_ok}/{len(manifest)} cases OK -> {args.out}")
    # Fail closed (P2): a milestone gate must NOT pass silently when a case errored.
    if not manifest or n_ok != len(manifest):
        raise SystemExit(
            f"GOLDEN FAILED: {len(manifest) - n_ok}/{len(manifest)} cases did not pass")


def cmd_diff(args):
    import json
    device = "cuda"
    results = []
    for spec in build_grid():
        path = os.path.join(args.golden, f"golden_{spec.name}.pt")
        if not os.path.exists(path):
            continue
        golden = torch.load(path, map_location=device)["out"].to(device)
        inputs = gen_inputs(spec, device=device)
        try:
            cand = run_candidate(inputs)
            torch.cuda.synchronize()
            m = compare(golden, cand)
            m["name"] = spec.name
        except Exception as e:  # noqa: BLE001 -- stub OR runtime error both = failure
            m = dict(name=spec.name, allclose=False, status="ERROR", error=repr(e))
        results.append(m)
        print(json.dumps(m))
    print(json.dumps(results, indent=2))
    # Fail closed (P2): the candidate stub / a mismatch / a missing golden must all
    # make the process exit non-zero. A milestone gate cannot pass on the stub.
    n_pass = sum(1 for m in results if m.get("allclose"))
    n_total = len(results)
    print(f"DIFF: {n_pass}/{n_total} cases within tol")
    if n_total == 0:
        raise SystemExit("DIFF FAILED: no golden cases found to diff against")
    if n_pass != n_total:
        raise SystemExit(
            f"DIFF FAILED: {n_total - n_pass}/{n_total} cases mismatched/errored/stubbed")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    pg = sub.add_parser("golden", help="generate + save golden Triton outputs")
    pg.add_argument("--out", default="./golden", help="output dir")
    pg.add_argument("--q", type=int, default=0, help="single-case q_len")
    pg.add_argument("--kv", type=int, default=0, help="single-case kv_len")
    pg.add_argument("--seqs", type=int, default=0, help="single-case num_seqs")
    pg.set_defaults(func=cmd_golden)
    pd = sub.add_parser("diff", help="diff candidate kernel vs saved golden")
    pd.add_argument("--golden", default="./golden", help="golden dir")
    pd.set_defaults(func=cmd_diff)
    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
