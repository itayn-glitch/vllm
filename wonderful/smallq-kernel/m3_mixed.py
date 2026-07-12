#!/usr/bin/env python3
"""Mixed-ragged prod shape: MTP-verify q=5 rows co-batched with one q~55 suffix
(the actual launch the SMALLQ gate captures: max_seqlen_q=55). Correctness vs
fp32 oracle + timing, incumbent split-1 vs FA4 sp0/sp8. Plus q=8..31 sub-bucket
(stays on M7 - sanity only)."""
import sys, math, zlib
sys.path.insert(0,"/opt/dlami/nvme/m7exp"); sys.path.insert(0,"/opt/dlami/nvme/v6build/ctx531/fa4")
import torch
from m7bench import make_case, run, SCALE, H, HK, D, PAGE, KSCALE, VSCALE, QSCALE
from flash_attn_interface import _flash_attn_forward
from flash_attn.cute.interface import _flash_attn_fwd
GQA=H//HK

def make_mixed(qlens, ctxs, seed):
    g=torch.Generator(device="cpu").manual_seed(seed)
    b=len(qlens)
    blocks_per=[math.ceil(c/PAGE) for c in ctxs]
    tot=sum(blocks_per)+8
    kc=(torch.randn(tot,PAGE,HK,D,generator=g)*0.7).clamp(-8,8).to(torch.float8_e4m3fn).cuda()
    vc=(torch.randn(tot,PAGE,HK,D,generator=g)*0.7).clamp(-8,8).to(torch.float8_e4m3fn).cuda()
    maxb=max(blocks_per); bt=torch.zeros(b,maxb,dtype=torch.int32)
    perm=torch.randperm(tot,generator=g); off=0
    for i,nb in enumerate(blocks_per):
        bt[i,:nb]=perm[off:off+nb]; off+=nb
    bt=bt.cuda()
    tq=sum(qlens)
    q=(torch.randn(tq,H,D,generator=g)*0.5).to(torch.bfloat16).cuda()
    cu=torch.tensor([0]+list(torch.cumsum(torch.tensor(qlens),0)),dtype=torch.int32,device="cuda")
    sk=torch.tensor(ctxs,dtype=torch.int32,device="cuda")
    kd=torch.full((b,HK),KSCALE,dtype=torch.float32,device="cuda")
    vd=torch.full((b,HK),VSCALE,dtype=torch.float32,device="cuda")
    out=torch.empty(tq,H,D,dtype=torch.bfloat16,device="cuda")
    return dict(q=q,kc=kc,vc=vc,out=out,cu=cu,seqused_k=sk,bt=bt,kd=kd,vd=vd,
                max_q=max(qlens),max_k=max(ctxs),qlens=qlens,ctxs=ctxs)

def oracle_from(qb,c):
    o=torch.empty(sum(c["qlens"]),H,D,dtype=torch.float32,device="cuda")
    for i in range(len(c["qlens"])):
        ql,kl=c["qlens"][i],c["ctxs"][i]; q0=int(c["cu"][i].item())
        blocks=c["bt"][i,:math.ceil(kl/PAGE)].long()
        kk=c["kc"][blocks].to(torch.bfloat16).float().reshape(-1,HK,D)[:kl]
        vv=c["vc"][blocks].to(torch.bfloat16).float().reshape(-1,HK,D)[:kl]
        qi=qb[q0:q0+ql].float()
        for h in range(H):
            hk=h//GQA
            s=(qi[:,h]@kk[:,hk].T)*SCALE*KSCALE
            pos=torch.arange(kl,device="cuda")[None,:]
            lim=(kl-ql+torch.arange(ql,device="cuda")+1)[:,None]
            s=s.masked_fill(pos>=lim,float("-inf"))
            o[q0:q0+ql,h]=(torch.softmax(s,-1)@vv[:,hk])*VSCALE
    return o

def bench(fn,it=40,wu=10):
    s,e=torch.cuda.Event(True),torch.cuda.Event(True)
    for _ in range(wu): fn()
    torch.cuda.synchronize(); ts=[]
    for _ in range(it):
        s.record();fn();e.record();torch.cuda.synchronize();ts.append(s.elapsed_time(e)*1000)
    ts.sort(); return ts[len(ts)//2]

cases=[
    ("mixed_9x5_1x55", [5]*9+[55], [9600]*9+[9600]),
    ("mixed_ragged",   [5,5,5,3,5,5,1,5,5,55], [4300,9600,12000,9600,17400,9600,8000,9600,24500,9600]),
    ("mixed_2pref",    [5]*8+[55,120], [9600]*10),
]
for name,qlens,ctxs in cases:
    c=make_mixed(qlens,ctxs,seed=zlib.crc32(name.encode())%(2**31))
    q_fp8=(c["q"].float()/QSCALE).clamp(-448,448).to(torch.float8_e4m3fn)
    q_deq=q_fp8.to(torch.bfloat16)*QSCALE
    ref=oracle_from(q_deq,c)
    qd=torch.full((len(qlens),HK),QSCALE,dtype=torch.float32,device="cuda")
    def inc():
        cq=dict(c); cq["q"]=q_fp8.to(torch.bfloat16)*QSCALE
        return run(_flash_attn_forward,cq,1)
    oi=inc().clone().float(); di=(oi-ref).abs(); t_inc=bench(inc)
    def mine(sp):
        o,_=_flash_attn_fwd(q_fp8,c["kc"],c["vc"],cu_seqlens_q=c["cu"],max_seqlen_q=c["max_q"],
            max_seqlen_k=c["max_k"],seqused_k=c["seqused_k"],page_table=c["bt"],
            softmax_scale=SCALE,causal=True,num_splits=sp,q_descale=qd,k_descale=c["kd"],v_descale=c["vd"])
        return o
    for sp in [0,4,8,12,16]:
        o=mine(sp).float(); d=(o-ref).abs()
        nan=int(torch.isnan(o).sum()+torch.isinf(o).sum())
        t=bench(lambda: mine(sp),it=30,wu=8)
        print(f"{name:16s} sp{sp}: inc={t_inc:7.1f}us mine={t:7.1f}us {t_inc/t:5.2f}x  "
              f"err inc={di.max().item():.1e} mine={d.max().item():.1e} nan={nan}")
print("M3_MIXED_DONE")
