# SPDX-License-Identifier: Apache-2.0
"""Durable regression tests for the smallq-vg-bf16 route (review item 4).

Runnable on the lever image:
    pytest tests/wonderful/test_smallq_global_prefill.py -q
CPU-only tests always run; kernel tests skip without CUDA/FA4.
"""
import math
import pytest
import torch

from vllm.v1.attention.ops.smallq_global_prefill import (
    route_bucket_ok,
    route_volume_ok,
)

H, HK, D, PAGE = 32, 4, 512, 16
SCALE = 1.0 / math.sqrt(D)
QS, KS, VS = 1.07, 1.19, 0.83


# ---------------------------------------------------------------- predicates
@pytest.mark.parametrize("q,expected", [
    (31, False), (32, True), (55, True), (255, True), (256, False), (1, False),
])
def test_bucket_boundaries(q, expected):
    assert route_bucket_ok(q) is expected


@pytest.mark.parametrize("nseqs,max_k,max_vol,expected", [
    (1, 65536, 65536, True),      # exactly at the limit -> fires
    (1, 65537, 65536, False),     # one past -> blocked
    (5, 11000, 65536, True),      # c8-class mixed launch (55k) -> fires
    (6, 11000, 65536, False),     # c20-class -> blocked
    (10, 9600, 65536, False),     # the DECOMP c10 launch -> blocked
    (1, 9600, 0, False),          # MAX_VOL=0 disables routing entirely
])
def test_volume_boundaries(nseqs, max_k, max_vol, expected):
    assert route_volume_ok(nseqs, max_k, max_vol) is expected


def test_dispatch_source_matches_helpers():
    """The inline dispatch in triton_attn.py must gate on the same boundaries
    the helpers encode (and on the global-vs-sliding window + fp8 checks)."""
    import vllm.v1.attention.backends.triton_attn as t
    import inspect
    src = inspect.getsource(t)
    block = src.split("VLLM_WONDERFUL_SMALLQ_GLOBAL\n")[1].split("return output")[0]
    assert "envs.VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q" in block
    assert "< envs.VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q" in block
    assert "seqused_k.shape[0] * max_seqlen_k" in block
    assert "<= envs.VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL" in block
    assert 'self.sliding_window == (-1, -1)' in block          # global-only
    assert "query.dtype == self.fp8_dtype" in block            # fp8-q fail-closed
    assert "output_scale is None" in block


def test_mode_env_registered():
    import vllm.envs as envs
    assert envs.VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE in ("bf16", "fp8")
    assert isinstance(envs.VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL, int)


# ---------------------------------------------------------------- kernel (GPU)
def _has_fa4():
    try:
        from flash_attn.cute.interface import _flash_attn_fwd  # noqa: F401
        return True
    except Exception:
        return False


gpu = pytest.mark.skipif(
    not (torch.cuda.is_available() and _has_fa4()),
    reason="needs CUDA + FA4 CuTeDSL (PYTHONPATH=/opt/fa4)",
)


def _make_case(qlens, ctxs, seed=7):
    g = torch.Generator(device="cpu").manual_seed(seed)
    b = len(qlens)
    blocks_per = [math.ceil(c / PAGE) for c in ctxs]
    tot = sum(blocks_per) + 4
    kc = (torch.randn(tot, PAGE, HK, D, generator=g) * 0.7).clamp(-8, 8) \
        .to(torch.float8_e4m3fn).cuda()
    vc = (torch.randn(tot, PAGE, HK, D, generator=g) * 0.7).clamp(-8, 8) \
        .to(torch.float8_e4m3fn).cuda()
    bt = torch.zeros(b, max(blocks_per), dtype=torch.int32)
    perm = torch.randperm(tot, generator=g)
    off = 0
    for i, nb in enumerate(blocks_per):
        bt[i, :nb] = perm[off:off + nb]
        off += nb
    tq = sum(qlens)
    q_fp8 = (torch.randn(tq, H, D, generator=g) * 0.5 / QS).clamp(-448, 448) \
        .to(torch.float8_e4m3fn).cuda()
    cu = torch.tensor([0] + list(torch.cumsum(torch.tensor(qlens), 0)),
                      dtype=torch.int32, device="cuda")
    sk = torch.tensor(ctxs, dtype=torch.int32, device="cuda")
    kd = torch.full((b, HK), KS, dtype=torch.float32, device="cuda")
    vd = torch.full((b, HK), VS, dtype=torch.float32, device="cuda")
    out = torch.empty(tq, H, D, dtype=torch.bfloat16, device="cuda")
    return dict(q=q_fp8, kc=kc, vc=vc, out=out, cu=cu, sk=sk,
                bt=bt.cuda(), kd=kd, vd=vd, qlens=qlens, ctxs=ctxs)


def _oracle(c):
    qb = c["q"].to(torch.bfloat16) * QS
    o = torch.empty(sum(c["qlens"]), H, D, dtype=torch.float32, device="cuda")
    gqa = H // HK
    for i in range(len(c["qlens"])):
        ql, kl = c["qlens"][i], c["ctxs"][i]
        q0 = int(c["cu"][i].item())
        blocks = c["bt"][i, : math.ceil(kl / PAGE)].long()
        kk = c["kc"][blocks].to(torch.bfloat16).float().reshape(-1, HK, D)[:kl]
        vv = c["vc"][blocks].to(torch.bfloat16).float().reshape(-1, HK, D)[:kl]
        qi = qb[q0:q0 + ql].float()
        for h in range(H):
            hk = h // gqa
            s = (qi[:, h] @ kk[:, hk].T) * SCALE * KS
            pos = torch.arange(kl, device="cuda")[None, :]
            lim = (kl - ql + torch.arange(ql, device="cuda") + 1)[:, None]
            s = s.masked_fill(pos >= lim, float("-inf"))
            o[q0:q0 + ql, h] = (torch.softmax(s, -1) @ vv[:, hk]) * VS
    return o


def _run(c):
    from vllm.v1.attention.ops.smallq_global_prefill import (
        smallq_global_prefill_attention,
    )
    qd = torch.full((len(c["qlens"]), HK), QS, dtype=torch.float32,
                    device="cuda")
    smallq_global_prefill_attention(
        query=c["q"], key_cache=c["kc"], value_cache=c["vc"], out=c["out"],
        cu_seqlens_q=c["cu"], max_seqlen_q=max(c["qlens"]),
        max_seqlen_k=max(c["ctxs"]), seqused_k=c["sk"], block_table=c["bt"],
        q_descale=qd, k_descale=c["kd"], v_descale=c["vd"],
        softmax_scale=SCALE, q_scale_float=QS, k_scale_float=KS,
        v_scale_float=VS)
    return c["out"]


@gpu
def test_bf16_parity_single():
    c = _make_case([55], [512])
    o = _run(c).float()
    d = (o - _oracle(c)).abs()
    assert not torch.isnan(o).any() and not torch.isinf(o).any()
    assert d.max().item() < 1e-3, f"err {d.max().item():.2e} beyond bf16 class"


@gpu
def test_bf16_parity_mixed_ragged():
    c = _make_case([5, 3, 55], [700, 512, 640])
    o = _run(c).float()
    d = (o - _oracle(c)).abs()
    assert not torch.isnan(o).any()
    assert d.max().item() < 1e-3


@gpu
def test_scratch_reuse_and_growth():
    import vllm.v1.attention.ops.smallq_global_prefill as m
    m._scratch.clear()
    c1 = _make_case([55], [512])
    _run(c1)
    buf1 = m._scratch[c1["q"].device]
    _run(c1)
    assert m._scratch[c1["q"].device][0].data_ptr() == buf1[0].data_ptr(), \
        "same-size call must reuse scratch"
    c2 = _make_case([55, 40], [2048, 2048])
    _run(c2)
    assert m._scratch[c2["q"].device][0].shape[0] >= 2 * 2048, "scratch must grow"
