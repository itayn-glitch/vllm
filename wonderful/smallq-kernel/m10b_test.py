#!/usr/bin/env python3
"""M10b gate harness for the FUSED fp8-load->bf16-math kernel.

Target mode: PAGED fp8 K/V read directly (no external gather), Q handed as bf16,
kernel converts K and V fp8->bf16 on load (K-convert = NEW, V-convert = existing
Arm C), QK + PV both bf16. This must reproduce M6's bf16-MATH arithmetic:
    O = softmax( Q_bf16 @ BF16(dequant(K_fp8)).T * scale ) @ BF16(dequant(V_fp8))
=> op error vs fp32 oracle must be ~1e-4 (bf16 class), NOT ~5e-3 (fp8-QK class).

Gate:
  * runs (compiles) on the isolated fa4k tree
  * err_max ~<3e-4 (M6/full-bf16 class); if it lands ~3e-3 the QK is still fp8 -> bug
  * timing vs native-fp8 paged (the ceiling) + report fraction of M6's 394us gather recovered

Invocation contract (what the interface must accept for the fused mode):
  _flash_attn_fwd(q_bf16, k_fp8_paged, v_fp8_paged, page_table=..., seqused_k=...,
                  k_descale=(b,HK), v_descale=(b,HK), causal=True, num_splits=...,
                  <fused-mode selector: e.g. auto when q.dtype==bf16 and k.dtype==fp8>)
The selector detail is the implementer's choice; keep it explicit + gated.
"""
import sys, math, zlib, time
sys.path.insert(0, "/opt/dlami/nvme/m7exp")
sys.path.insert(0, "/opt/dlami/nvme/smallq/fa4k")   # ISOLATED copy under edit
import torch
from m7bench import make_case, run, SCALE, H, HK, D, PAGE, KSCALE, VSCALE, QSCALE
from flash_attn_interface import _flash_attn_forward   # incumbent (py-baseline via its own PYTHONPATH)
from flash_attn.cute.interface import _flash_attn_fwd

GQA = H // HK


def oracle_bf16math(c):
    """M6 contract: bf16 Q, bf16-dequant K/V, bf16 dots, fp32 accumulate reference."""
    o = torch.empty(sum(c["qlens"]), H, D, dtype=torch.float32, device="cuda")
    for i in range(len(c["qlens"])):
        ql, kl = c["qlens"][i], c["ctxs"][i]
        q0 = int(c["cu"][i].item())
        blocks = c["bt"][i, : math.ceil(kl / PAGE)].long()
        kk = (c["kc"][blocks].to(torch.bfloat16) * KSCALE).float().reshape(-1, HK, D)[:kl]
        vv = (c["vc"][blocks].to(torch.bfloat16) * VSCALE).float().reshape(-1, HK, D)[:kl]
        qi = (c["q_bf16"][q0:q0 + ql]).float()
        for h in range(H):
            hk = h // GQA
            s = (qi[:, h] @ kk[:, hk].T) * SCALE
            pos = torch.arange(kl, device="cuda")[None, :]
            lim = (kl - ql + torch.arange(ql, device="cuda") + 1)[:, None]
            s = s.masked_fill(pos >= lim, float("-inf"))
            o[q0:q0 + ql, h] = torch.softmax(s, -1) @ vv[:, hk]
    return o


def bench(fn, it=30, wu=8):
    s, e = torch.cuda.Event(True), torch.cuda.Event(True)
    for _ in range(wu):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(it):
        s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    for q, ctx, b in [(55, 9600, 1), (32, 9600, 1)]:
        key = f"q{q}_c{ctx}_b{b}"
        c = make_case(q, ctx, b, seed=zlib.crc32(key.encode()) % (2**31))
        # q as bf16 (host dequant of the fp8 query, as M6 does)
        q_fp8 = (c["q"].float() / QSCALE).clamp(-448, 448).to(torch.float8_e4m3fn)
        c["q_bf16"] = q_fp8.to(torch.bfloat16) * QSCALE
        ref = oracle_bf16math(c)
        qd = torch.full((b, HK), QSCALE, dtype=torch.float32, device="cuda")

        def fused(sp=4):
            # FUSED: bf16 Q, fp8 paged K/V, convert-on-load both, bf16 QK+PV.
            # op-gate: fold k_scale into softmax_scale, post-scale output by v_scale
            # (isolates the in-kernel CONVERT + bf16-QK math; per-kvhead descale routing
            # is a separate integration edit, deferred). Constant KSCALE/VSCALE here.
            o, _ = _flash_attn_fwd(
                c["q_bf16"], c["kc"], c["vc"],
                cu_seqlens_q=c["cu"], max_seqlen_q=c["max_q"], max_seqlen_k=c["max_k"],
                seqused_k=c["seqused_k"], page_table=c["bt"],
                softmax_scale=SCALE * KSCALE, causal=True, num_splits=sp,
            )
            return o * VSCALE

        try:
            o = fused().float()
            d = (o - ref).abs()
            nan = int(torch.isnan(o).sum() + torch.isinf(o).sum())
            t = bench(lambda: fused())
            cls = "bf16-OK" if d.max().item() < 3e-4 else ("fp8-CLASS-BUG" if d.max().item() > 2e-3 else "MARGINAL")
            print(f"{key} FUSED: {t:7.1f}us err_max={d.max().item():.2e} mean={d.mean().item():.2e} nan={nan} -> {cls}")
        except Exception as ex:
            import traceback; traceback.print_exc()
            print(f"{key} FUSED FAILED: {type(ex).__name__}: {str(ex)[:200]}")
    print("M10B_TEST_DONE")


if __name__ == "__main__":
    main()
