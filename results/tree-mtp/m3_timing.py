"""M3 draft-loop cost: time per-decode-step wall for eager tree vs eager chain-K4.

Both arms enforce_eager, so the target verify (flat 69-72ms in q, both q=5 and q=25)
cancels in the delta -> step_tree - step_chain isolates the tree's EXTRA draft cost
(W*(D-1)+1 draft forwards vs chain's K-1) + tree-accept overhead. This is the M3
"new capture unknown" priced in eager form (an upper bound on what graphing must remove).

Usage: m3_timing.py <arm: tree|chain> <out.json>
"""
import os, sys, json, time

ARM = sys.argv[1]
OUT = sys.argv[2]
os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
os.environ["VLLM_LOGGING_LEVEL"] = "WARNING"
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ["VLLM_WONDERFUL_GEMMA4_MTP_V2_RUNNER"] = "1"
os.environ["VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D"] = "1"
os.environ["VLLM_WONDERFUL_FLASH_GLOBAL"] = "1"
os.environ["VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q"] = "32"
if ARM == "tree":
    os.environ["VLLM_WONDERFUL_TREE_MTP"] = "1"
    os.environ["VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_MAX_Q"] = "25"
    os.environ["VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS"] = "600"
    K = 24
else:
    os.environ["VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS"] = "120"
    K = 4

import torch, numpy as np, random
from vllm import LLM, SamplingParams

CTX = 9600
STEPS = 100
llm = LLM(model="/models/gemma4-fp8", enforce_eager=True, enable_prefix_caching=False,
          trust_remote_code=True, max_model_len=12288, gpu_memory_utilization=0.90,
          max_num_seqs=16, kv_cache_dtype="fp8_e4m3", attention_backend="TRITON_ATTN",
          enable_chunked_prefill=False, max_num_batched_tokens=12288,
          speculative_config={"method": "gemma4_mtp", "model": "/models/gemma4-assistant",
                              "num_speculative_tokens": K})

runner = llm.collective_rpc(lambda w: w.model_runner)[0]
S = {"on": False, "step": []}
# V2 runner drives steps via execute_model; time the whole call.
orig = runner.execute_model
def timed(*a, **k):
    if not S["on"]:
        return orig(*a, **k)
    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
    e0.record(); out = orig(*a, **k); e1.record(); torch.cuda.synchronize()
    S["step"].append(e0.elapsed_time(e1))
    return out
runner.execute_model = timed

random.seed(0)
res = {"arm": ARM, "K": K, "by_B": {}}
for B in (1, 10):
    prompts = [{"prompt_token_ids": [random.randint(10, 100000) for _ in range(CTX)]}
               for _ in range(B)]
    S["on"] = False
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=8), use_tqdm=False)
    S["step"] = []; S["on"] = True
    llm.generate(prompts, SamplingParams(temperature=0, max_tokens=STEPS), use_tqdm=False)
    S["on"] = False
    st = np.array(S["step"])
    st = st[st <= np.percentile(st, 98)]  # drop prefill spikes
    res["by_B"][str(B)] = {"step_p50_ms": float(np.percentile(st, 50)),
                           "step_p90_ms": float(np.percentile(st, 90)),
                           "n": int(len(st))}
    print(f"{ARM} B={B}: step_p50={res['by_B'][str(B)]['step_p50_ms']:.2f}ms "
          f"p90={res['by_B'][str(B)]['step_p90_ms']:.2f} n={len(st)}", flush=True)

json.dump(res, open(OUT, "w"))
print("M3TIMING_DONE", ARM, flush=True)
