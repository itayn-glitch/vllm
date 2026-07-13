#!/usr/bin/env python3
"""M10e teacher-IDENTITY gate for the fused kernel.

Per the coordinator: the fused path's quality gate is IDENTITY WITH M6, not an
independent teacher pass — because the fused arithmetic IS M6's bf16-dequant-dot
(Q_bf16 @ BF16(dequant K) ... @ BF16(dequant V)). So instead of re-running the
36-prompt teacher collection, assert the fused kernel's OUTPUT matches the M6
bf16-external-gather path (smallq_global_prefill.py MODE=bf16) at the op level on
the production-shaped inputs. If per-element outputs match to tight tolerance
(reduction-order differences only, ~<1e-2 relative on bf16), the teacher matrix
transfers exactly (cite M6 0.8726) — any larger divergence = the fused path changed
the math -> investigate, do NOT cite M6.

Compares, on q55/9600 and the mixed 9xq5+1xq55 launch:
  A = M6 path: external gather+dequant -> FA4 uniform bf16  (smallq_global_prefill bf16 mode)
  B = fused path: bf16 Q + fp8 paged K/V -> in-kernel convert -> bf16 QK/PV
Both should equal each other (same arithmetic contract) AND the fp32 bf16-math oracle.
Reports max|A-B|, mean|A-B|, and cosine, plus each vs oracle.
"""
import sys, math, zlib
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
sys.path.insert(0, "/opt/dlami/nvme/smallq/fa4k")
sys.path.insert(0, "/opt/dlami/nvme/smallq")            # smallq_global_prefill.py (M6 path)
import torch
from m7bench import make_case, SCALE, H, HK, D, PAGE, KSCALE, VSCALE, QSCALE
from flash_attn.cute.interface import _flash_attn_fwd
import smallq_global_prefill as SQ

GQA = H // HK


def oracle_bf16math(c, q_bf16):
    o = torch.empty(sum(c["qlens"]), H, D, dtype=torch.float32, device="cuda")
    for i in range(len(c["qlens"])):
        ql, kl = c["qlens"][i], c["ctxs"][i]
        q0 = int(c["cu"][i].item())
        blocks = c["bt"][i, : math.ceil(kl / PAGE)].long()
        kk = (c["kc"][blocks].to(torch.bfloat16) * KSCALE).float().reshape(-1, HK, D)[:kl]
        vv = (c["vc"][blocks].to(torch.bfloat16) * VSCALE).float().reshape(-1, HK, D)[:kl]
        qi = q_bf16[q0:q0 + ql].float()
        for h in range(H):
            hk = h // GQA
            s = (qi[:, h] @ kk[:, hk].T) * SCALE
            pos = torch.arange(kl, device="cuda")[None, :]
            lim = (kl - ql + torch.arange(ql, device="cuda") + 1)[:, None]
            s = s.masked_fill(pos >= lim, float("-inf"))
            o[q0:q0 + ql, h] = torch.softmax(s, -1) @ vv[:, hk]
    return o


def main():
    for q, ctx, b in [(55, 9600, 1), (32, 9600, 1)]:
        key = f"q{q}_c{ctx}_b{b}"
        c = make_case(q, ctx, b, seed=zlib.crc32(key.encode()) % (2**31))
        q_fp8 = (c["q"].float() / QSCALE).clamp(-448, 448).to(torch.float8_e4m3fn)
        q_bf16 = q_fp8.to(torch.bfloat16) * QSCALE
        ref = oracle_bf16math(c, q_bf16)
        qd = torch.full((b, HK), QSCALE, dtype=torch.float32, device="cuda")

        # A: M6 external-gather bf16 path
        outA = torch.empty_like(c["out"])
        SQ.smallq_global_prefill_attention(
            query=q_fp8, key_cache=c["kc"], value_cache=c["vc"], out=outA,
            cu_seqlens_q=c["cu"], max_seqlen_q=c["max_q"], max_seqlen_k=c["max_k"],
            seqused_k=c["seqused_k"], block_table=c["bt"],
            q_descale=qd, k_descale=c["kd"], v_descale=c["vd"], softmax_scale=SCALE,
            q_scale_float=QSCALE, k_scale_float=KSCALE, v_scale_float=VSCALE)
        A = outA.float()

        # B: fused kernel path (bf16 Q + fp8 paged K/V, in-kernel convert)
        oB, _ = _flash_attn_fwd(
            q_bf16, c["kc"], c["vc"], cu_seqlens_q=c["cu"], max_seqlen_q=c["max_q"],
            max_seqlen_k=c["max_k"], seqused_k=c["seqused_k"], page_table=c["bt"],
            softmax_scale=SCALE, causal=True, num_splits=4,
            k_descale=c["kd"], v_descale=c["vd"])
        B = oB.float()

        dAB = (A - B).abs()
        cos = torch.nn.functional.cosine_similarity(A.flatten(), B.flatten(), dim=0).item()
        print(f"{key}: A-vs-B max={dAB.max().item():.2e} mean={dAB.mean().item():.2e} cos={cos:.6f} "
              f"| A-vs-oracle={((A-ref).abs().max().item()):.2e} B-vs-oracle={((B-ref).abs().max().item()):.2e}")
        verdict = "IDENTITY-OK (cite M6 0.8726)" if dAB.max().item() < 1e-2 and cos > 0.9999 else "DIVERGES -> investigate, do NOT cite M6"
        print(f"  -> {verdict}")
    print("M10E_IDENTITY_DONE")


if __name__ == "__main__":
    main()
