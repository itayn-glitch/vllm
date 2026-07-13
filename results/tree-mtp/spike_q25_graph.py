"""tree-MTP M3-first GRAPH SPIKE: price the q=25 uniform-decode verify under FULL cudagraph.

Arms (one per invocation):
  A: K=4  stock            -> control; graphed chain verify anchor (~18/20 ms expected)
  B: K=24 stock q-cap      -> tree-width verify lands on the 2D unified path (fallback price)
  C: K=24 cap=25 rows=600  -> tree-width verify on the 3D split-KV verifier (gate number)

Method: real spec engine (gemma4_mtp) with cuda graphs ENABLED (no enforce_eager).
K=24 chain makes every decode step a q=25 uniform-decode verify — byte-for-byte the same
kernel/graph shape a D4 tree with 24 nodes would use (verify cost depends only on q, not
on mask contents; qq_bias adds one masked tile load, priced separately in M2).

Timings (CUDA events, python-level wrappers that survive graph replay because replay is
launched from execute_model):
  - runner.execute_model        -> step_total
  - runner.drafter.propose      -> draft_total (per step)
  verify+host = step_total - draft_total. Report p50/p90 per B in {1,10}.
Also dumps the unified-attention route counters (3d vs 2d) as ground truth for which
kernel actually served the verify, and captures graph-capture wall time + GPU mem.

Usage: spike_q25_graph.py <out_json> <K> [cap] [rows]
  cap: value for the small-q 3D verifier max_seqlen_q cap (default 8 = stock)
  rows: SMALL_Q_3D_ROWS (default 120)
"""
import os, sys, json, time

OUT = sys.argv[1]
K = int(sys.argv[2])
CAP = int(sys.argv[3]) if len(sys.argv) > 3 else 8
ROWS = int(sys.argv[4]) if len(sys.argv) > 4 else 120

os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_LOGGING_LEVEL"] = "WARNING"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["VLLM_WONDERFUL_GEMMA4_MTP_V2_RUNNER"] = "1"
os.environ["VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D"] = "1"
os.environ["VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS"] = str(ROWS)
os.environ["VLLM_WONDERFUL_FLASH_GLOBAL"] = "1"
os.environ["VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q"] = "32"

# ---- SPIKE-SCOPED dev overlay: raise the 3D small-q verifier q-cap (NOT prod code) ----
if CAP != 8:
    import vllm.v1.attention.ops.triton_unified_attention as tua
    _orig = tua.can_use_small_q_3d_verifier
    def _patched(*, enabled, max_seqlen_q, num_query_tokens, softmax_segm_rows,
                 sliding_window_val=0, chunk_lookback=-1, use_causal=True,
                 use_per_seq_causal=False, use_mm_prefix=False, is_batch_invariant=False):
        return (enabled and 1 < max_seqlen_q <= CAP and sliding_window_val <= 0
                and chunk_lookback == -1 and use_causal and not use_per_seq_causal
                and not use_mm_prefix and not is_batch_invariant
                and softmax_segm_rows is not None
                and num_query_tokens <= softmax_segm_rows)
    tua.can_use_small_q_3d_verifier = _patched
    # backends module imported it by name -> patch there too
    import vllm.v1.attention.backends.triton_attn as ta
    ta.can_use_small_q_3d_verifier = _patched
    print(f"SPIKE: 3D verifier q-cap raised to {CAP}", flush=True)

import torch, numpy as np, random
from vllm import LLM, SamplingParams

CTX = 9600
STEPS = 160
SPEC = {"method": "gemma4_mtp", "model": "/models/gemma4-assistant",
        "num_speculative_tokens": K}

t_init0 = time.time()
llm = LLM(model="/models/gemma4-fp8", enable_prefix_caching=False,
          trust_remote_code=True, max_model_len=12288, gpu_memory_utilization=0.90,
          max_num_seqs=16, kv_cache_dtype="fp8_e4m3", attention_backend="TRITON_ATTN",
          enable_chunked_prefill=False, max_num_batched_tokens=12288,
          speculative_config=SPEC)
t_init = time.time() - t_init0
mem_after_init = torch.cuda.memory_allocated() / (1 << 30)

def _get_runner(worker):
    return worker.model_runner
runner = llm.collective_rpc(_get_runner)[0]

# ---- timing wrappers ----
S = {"on": False, "step": [], "draft": [], "step_rows": []}

orig_exec = runner.execute_model
def timed_exec(*a, **kw):
    if not S["on"]:
        return orig_exec(*a, **kw)
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    out = orig_exec(*a, **kw)
    e1.record(); torch.cuda.synchronize()
    S["step"].append(e0.elapsed_time(e1))
    return out
runner.execute_model = timed_exec

drafter = getattr(runner, "drafter", None)
if drafter is not None and hasattr(drafter, "propose"):
    orig_prop = drafter.propose
    def timed_prop(*a, **kw):
        if not S["on"]:
            return orig_prop(*a, **kw)
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        out = orig_prop(*a, **kw)
        e1.record(); torch.cuda.synchronize()
        S["draft"].append(e0.elapsed_time(e1))
        return out
    drafter.propose = timed_prop

def route_counters():
    # unified-attention route stats live on the impl objects; sum across layers
    tot = {"attempts": 0, "d3": 0, "d2": 0, "non_decode": 0}
    try:
        fwd_ctx = runner.vllm_config.compilation_config.static_forward_context
        for name, layer in fwd_ctx.items():
            impl = getattr(layer, "impl", None)
            if impl is None:
                continue
            tot["attempts"] += getattr(impl, "_decode_route_attempts", 0)
            tot["d3"] += getattr(impl, "_decode_route_3d", 0)
            tot["d2"] += getattr(impl, "_decode_route_2d", 0)
            tot["non_decode"] += getattr(impl, "_decode_route_non_decode", 0)
    except Exception as e:
        tot["err"] = str(e)
    return tot

random.seed(0)
res = {"K": K, "q": K + 1, "cap": CAP, "rows_env": ROWS, "ctx": CTX,
       "init_wall_s": t_init, "mem_after_init_gib": mem_after_init, "by_B": {}}
routes0 = route_counters()

for B in (1, 10):
    prompts = [{"prompt_token_ids": [random.randint(10, 100000) for _ in range(CTX)]}
               for _ in range(B)]
    S["on"] = False
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)  # warm
    S["step"] = []; S["draft"] = []; S["on"] = True
    t0 = time.time()
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=STEPS), use_tqdm=False)
    S["on"] = False
    wall = time.time() - t0
    st = np.array(S["step"]); dr = np.array(S["draft"]) if S["draft"] else np.array([0.0])
    # drop prefill step(s): the largest 1-2 outliers at the start
    if len(st) > 4:
        st_sorted = np.sort(st)
        cut = st_sorted[int(len(st) * 0.98)]  # robust: drop top 2% (prefill spikes)
        st_dec = st[st <= cut]
    else:
        st_dec = st
    n = min(len(st), len(dr))
    vh = (st[:n] - dr[:n]) if len(S["draft"]) else None  # verify+host per step
    res["by_B"][str(B)] = {
        "step_p50_ms": float(np.percentile(st_dec, 50)),
        "step_p90_ms": float(np.percentile(st_dec, 90)),
        "draft_p50_ms": float(np.percentile(dr, 50)),
        "verify_plus_host_p50_ms": float(np.percentile(vh, 50)) if vh is not None else None,
        "verify_plus_host_p90_ms": float(np.percentile(vh, 90)) if vh is not None else None,
        "n_steps": int(len(st)), "wall_s": wall,
    }
    print(f"B={B} q={K+1} cap={CAP}: step_p50={res['by_B'][str(B)]['step_p50_ms']:.2f} "
          f"draft_p50={res['by_B'][str(B)]['draft_p50_ms']:.2f} "
          f"verify+host_p50={res['by_B'][str(B)]['verify_plus_host_p50_ms']}", flush=True)

routes1 = route_counters()
res["routes_delta"] = {k: routes1.get(k, 0) - routes0.get(k, 0) for k in ("attempts", "d3", "d2", "non_decode")}
res["routes_end"] = routes1
res["mem_peak_gib"] = torch.cuda.max_memory_allocated() / (1 << 30)
json.dump(res, open(OUT, "w"), indent=2)
print("SPIKE_DONE", OUT, json.dumps(res["routes_delta"]), flush=True)
