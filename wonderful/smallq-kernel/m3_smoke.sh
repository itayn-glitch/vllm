#!/usr/bin/env bash
# M3 smoke: v5.3.1 image + additively-patched triton_attn/envs + new ops file +
# /opt/fa4 bind-mount, single engine gpu4, SMALLQ_GLOBAL=1. Verifies boot, fires,
# temp-0 output sanity vs arm-OFF, and a quick c1 warm probe both arms.
set -uo pipefail
D=/opt/dlami/nvme/smallq
O=$D/out
PROBE=/opt/dlami/nvme/c20prof/c20probe.py
MODELS=/opt/dlami/nvme/models
U=http://localhost:18500/v1
M=wonderful/gemma-ttfs
CN=smallq3
IMG=gemma4-m7-together:dp-router-v531
FA4SRC=/opt/dlami/nvme/v6build/ctx531/fa4
mkdir -p $O $D/patched $D/cutecache_c
log(){ echo "$(date -u +%H:%M:%S) $*" | tee -a $O/m3_orch.log; }

# 1) extract image files (source of truth) and patch additively
TA_PATH=/opt/build/gemma-vllm/vllm/v1/attention/backends/triton_attn.py
ENVS_PATH=/opt/build/gemma-vllm/vllm/envs.py
log "in-image paths: $TA_PATH $ENVS_PATH"
CID=$(docker create $IMG)
docker cp $CID:$TA_PATH $D/patched/triton_attn.orig.py
docker cp $CID:$ENVS_PATH $D/patched/envs.orig.py
docker rm $CID >/dev/null
mkdir -p $D/patched/src && cp $D/patched/triton_attn.orig.py $D/patched/src/triton_attn.py && cp $D/patched/envs.orig.py $D/patched/src/envs.py
python3 $D/m3_patch.py $D/patched/src $D/patched || { log "PATCH FAILED"; exit 1; }
OPS_DIR=$(dirname $(dirname $TA_PATH))/ops
log "ops dir: $OPS_DIR"

run_arm(){ # $1=tag $2=SMALLQ env
  local tag=$1 sq=$2
  docker rm -f $CN >/dev/null 2>&1; sleep 2
  docker run -d --name $CN --gpus '"device=4"' \
    -e GPU_COUNT=1 -e NUM_SPEC=4 -e PREWARM_TIMEOUT_S=360 -e METRICS_TOKEN=sq \
    -e VLLM_WONDERFUL_SMALLQ_GLOBAL=$sq \
    -e PYTHONPATH=/opt/fa4 \
    -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLE=1 \
    -e FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/cutecache \
    -v $MODELS/gemma4-fp8:/models/gemma4-fp8:ro \
    -v $MODELS/gemma4-assistant:/models/gemma4-assistant:ro \
    -v $MODELS/warmup-prompt.txt:/models/warmup-prompt.txt:ro \
    -v $D/patched/triton_attn.py:$TA_PATH:ro \
    -v $D/patched/envs.py:$ENVS_PATH:ro \
    -v $D/smallq_global_prefill.py:$OPS_DIR/smallq_global_prefill.py:ro \
    -v $FA4SRC:/opt/fa4:ro \
    -v $D/cutecache_c:/cutecache \
    -p 18500:8000 $IMG > $O/docker_${tag}.log 2>&1
  local code=000
  for i in $(seq 1 240); do
    code=$(curl -s -o /dev/null -w "%{http_code}" -m4 http://localhost:18500/health 2>/dev/null)
    [ "$code" = "200" ] && break; sleep 3
  done
  log "[$tag] health=$code after ~$((i*3))s"
  [ "$code" = "200" ] || { docker logs $CN 2>&1 | tail -40 >> $O/m3_orch.log; log "[$tag] BOOT FAILED"; return 1; }
  # settle (JIT absorb) + warm c1 probe: sticky warm-prefix suffix turns => q~55 fires
  python3 $PROBE $U $M 1 40 10 $O/m3_settle_${tag}.json 0 > $O/m3_settle_${tag}.log 2>&1
  python3 $PROBE $U $M 1 60 10 $O/m3_c1_${tag}.json 0 > $O/m3_c1_${tag}.log 2>&1
  log "[$tag] c1 ttfs_p50=$(python3 -c "import json;print(json.load(open('$O/m3_c1_${tag}.json'))['agg']['ttfs_p50_ms'])" 2>/dev/null)"
  # temp-0 determinism sample
  curl -s -m 60 $U/chat/completions -H 'Content-Type: application/json' -d '{
    "model":"'$M'","temperature":0,"max_tokens":80,
    "messages":[{"role":"user","content":"List the first 8 prime numbers, comma-separated, then say DONE."}]}' \
    | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > $O/m3_temp0_${tag}.txt 2>&1
  log "[$tag] temp0: $(cat $O/m3_temp0_${tag}.txt | head -2 | tr '\n' ' ')"
  docker logs $CN 2>&1 | grep -i "SMALLQ_GLOBAL fired" | tail -3 >> $O/m3_orch.log
  local fires=$(docker logs $CN 2>&1 | grep -ci "SMALLQ_GLOBAL fired")
  log "[$tag] smallq fire-log lines=$fires"
  docker logs $CN 2>&1 | grep -iE "error|traceback" | grep -viE "error=None|errors=0" | tail -5 >> $O/m3_orch.log
  return 0
}

run_arm on 1 || exit 1
run_arm off 0 || exit 1
docker rm -f $CN >/dev/null 2>&1
diff -q $O/m3_temp0_on.txt $O/m3_temp0_off.txt >/dev/null && log "temp0 IDENTICAL across arms" || log "temp0 DIFFERS across arms (expected: different arithmetic contract; adjudicated by teacher matrix)"
touch $O/M3_DONE
log M3_DONE
