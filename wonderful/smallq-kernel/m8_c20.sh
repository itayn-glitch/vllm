#!/usr/bin/env bash
# M8 c20 throughput noise-floor experiment (review item 2).
# 3 arms x 2 boots (order base,vg,aa,aa,vg,base), 3 x warm-c20-only cells per boot.
# aa = SMALLQ=1 + MAX_VOL=0 (route disabled by construction) -> any aa-vs-base delta
# is the pure noise floor of the method. vg = shipped config (MAX_VOL=65536).
set -uo pipefail
D=/opt/dlami/nvme/smallq
OUT=$D/bench8; mkdir -p $OUT
BENCH=/opt/dlami/nvme/bench/stress_llm_endpoint.py
MODELS=/opt/dlami/nvme/models
IMG=gemma4-m7-together:dp-router-v531
TA=/opt/build/gemma-vllm/vllm/v1/attention/backends/triton_attn.py
EV=/opt/build/gemma-vllm/vllm/envs.py
OPS=/opt/build/gemma-vllm/vllm/v1/attention/ops
PORT=18600; U="http://localhost:${PORT}/v1"; MODEL="wonderful/gemma-ttfs"
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }

boot_and_bench(){ # $1=arm $2=bootidx  arm in base|vg|aa
  local arm=$1 bi=$2 CN="smallq8"
  local SQ=0 MV=65536
  case $arm in vg) SQ=1; MV=65536;; aa) SQ=1; MV=0;; base) SQ=0;; esac
  docker rm -f $CN >/dev/null 2>&1; sleep 2
  docker run -d --name $CN --gpus '"device=6,7"' \
    -e GPU_COUNT=2 -e NUM_SPEC=4 -e PREWARM_TIMEOUT_S=600 -e METRICS_TOKEN=sq \
    -e VLLM_WONDERFUL_SMALLQ_GLOBAL=$SQ \
    -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE=bf16 \
    -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_VOL=$MV \
    -e PYTHONPATH=/opt/fa4 \
    -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLE=1 -e FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/cutecache \
    -v "$MODELS/gemma4-fp8:/models/gemma4-fp8:ro" \
    -v "$MODELS/gemma4-assistant:/models/gemma4-assistant:ro" \
    -v "$MODELS/warmup-prompt.txt:/models/warmup-prompt.txt:ro" \
    -v $D/patched/triton_attn.py:$TA:ro \
    -v $D/patched/envs.py:$EV:ro \
    -v $D/smallq_global_prefill.py:$OPS/smallq_global_prefill.py:ro \
    -v /opt/dlami/nvme/v6build/ctx531/fa4:/opt/fa4:ro \
    -v $D/cutecache_c:/cutecache \
    -p ${PORT}:8000 "$IMG" >/dev/null 2>&1
  local code=000
  for i in $(seq 1 700); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -m 4 "http://localhost:${PORT}/health" 2>/dev/null)
    [ "$code" = "200" ] && break
    [ "$(docker inspect -f '{{.State.Running}}' $CN 2>/dev/null)" != "true" ] && { code=DEAD; break; }
    sleep 1
  done
  log "[$arm/$bi] health=$code"
  [ "$code" = "200" ] || { docker logs $CN > "$OUT/${arm}_${bi}_bootfail.log" 2>&1; docker rm -f $CN >/dev/null 2>&1; return 1; }
  python3 /opt/dlami/nvme/c20prof/c20probe.py "$U" "$MODEL" 4 80 20 "$OUT/settle_${arm}_${bi}.json" 0 > /dev/null 2>&1
  for rep in 0 1 2; do
    python3 "$BENCH" --url "$U" --model "$MODEL" --api-key x \
      --rungs "20" --requests-per-rung 100 \
      --warmup-sessions 8 --cache-profile off --seed $((bi*10+rep)) \
      --session-header x-session-id \
      --out "$OUT/c20_${arm}_${bi}_${rep}.json" > "$OUT/c20_${arm}_${bi}_${rep}.log" 2>&1
    log "[$arm/$bi/rep$rep] done"
  done
  docker logs $CN 2>&1 | grep -c "SMALLQ_GLOBAL fired" > "$OUT/fires_${arm}_${bi}.txt" || true
  docker rm -f $CN >/dev/null 2>&1
}

for spec in base:0 vg:0 aa:0 aa:1 vg:1 base:1; do
  arm=${spec%%:*}; bi=${spec##*:}
  boot_and_bench $arm $bi || log "ARM $arm/$bi FAILED"
done
touch $OUT/M8_DONE; log M8_DONE
