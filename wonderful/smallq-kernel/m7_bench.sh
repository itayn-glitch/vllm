#!/usr/bin/env bash
# m4_bench.sh <ARM base|smallq> — version-bench arm on dp-router-v531 DP2 (gpu4,5).
# ZERO-CONFOUND: both arms bind-mount the IDENTICAL patched triton_attn/envs/ops
# files + /opt/fa4; ONLY VLLM_WONDERFUL_SMALLQ_GLOBAL differs (split1-ab pattern).
set -uo pipefail
ARM="${1:?arm base|smallq}"
case $ARM in base) SQ=0;; smallq) SQ=1;; *) echo bad arm; exit 1;; esac
D=/opt/dlami/nvme/smallq
OUT=$D/bench7/$ARM; mkdir -p "$OUT"
BENCH=/opt/dlami/nvme/bench/stress_llm_endpoint.py
TOOLB=/opt/dlami/nvme/verbench/toolstress.py
MODELS=/opt/dlami/nvme/models
IMG=gemma4-m7-together:dp-router-v531
TA_PATH=/opt/build/gemma-vllm/vllm/v1/attention/backends/triton_attn.py
ENVS_PATH=/opt/build/gemma-vllm/vllm/envs.py
OPS_DIR=/opt/build/gemma-vllm/vllm/v1/attention/ops
PORT=18500; U="http://localhost:${PORT}/v1"; MODEL="wonderful/gemma-ttfs"
SH="--session-header x-session-id"; CN="smallq-$ARM"; MTOK=sq
RUNGS="1,8,20"; SEEDS="0 1"; REQ=100
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a "$OUT/run.log"; }
fires(){ docker logs "$CN" 2>&1 | grep -c "SMALLQ_GLOBAL fired"; }
snap(){ { for p in 8100 8101; do echo "== worker :$p =="
  docker exec "$CN" sh -c "curl -s http://127.0.0.1:$p/metrics" 2>/dev/null \
   | grep -E "prefix_cache_(hits|queries)_total|num_requests_(running|waiting)|spec_decode_num_(accepted|draft)_tokens" || echo "(no metrics)"
  done; } > "$OUT/metrics_$1.txt" 2>&1; }

log "=== BRINGUP $ARM (SMALLQ_GLOBAL=$SQ) ==="
docker rm -f "$CN" >/dev/null 2>&1; sleep 2
docker run -d --name "$CN" --gpus '"device=4,5"' \
  -e GPU_COUNT=2 -e NUM_SPEC=4 -e PREWARM_TIMEOUT_S=600 -e METRICS_TOKEN=$MTOK \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL=$SQ \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE=bf16 \
  -e PYTHONPATH=/opt/fa4 \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLE=1 \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/cutecache \
  -v "$MODELS/gemma4-fp8:/models/gemma4-fp8:ro" \
  -v "$MODELS/gemma4-assistant:/models/gemma4-assistant:ro" \
  -v "$MODELS/warmup-prompt.txt:/models/warmup-prompt.txt:ro" \
  -v $D/patched/triton_attn.py:$TA_PATH:ro \
  -v $D/patched/envs.py:$ENVS_PATH:ro \
  -v $D/smallq_global_prefill.py:$OPS_DIR/smallq_global_prefill.py:ro \
  -v /opt/dlami/nvme/v6build/ctx531/fa4:/opt/fa4:ro \
  -v $D/cutecache_c:/cutecache \
  -p ${PORT}:8000 "$IMG" > "$OUT/container_id.txt" 2>&1
sleep 3
[ "$(docker inspect -f '{{.State.Running}}' "$CN" 2>/dev/null)" = "true" ] || { log FATAL-not-running; docker logs "$CN" > "$OUT/serve_fail.log" 2>&1; touch "$OUT/$ARM.FAILED"; exit 1; }
T0=$(date +%s); code=000
for i in $(seq 1 900); do
  code=$(curl -s -o /dev/null -w "%{http_code}" -m 4 "http://localhost:${PORT}/health" 2>/dev/null)
  [ "$code" = "200" ] && break
  [ "$(docker inspect -f '{{.State.Running}}' "$CN" 2>/dev/null)" != "true" ] && { code=DEAD; break; }
  sleep 1
done
[ "$code" = "200" ] || { log "FATAL health=$code"; docker logs "$CN" > "$OUT/serve_fail.log" 2>&1; touch "$OUT/$ARM.FAILED"; exit 1; }
log "HEALTH 200 in $(( $(date +%s) - T0 ))s"
docker logs "$CN" 2>&1 | grep -io 'num_speculative_tokens[^,}]*' | sort | uniq -c > "$OUT/kcheck.txt"
echo "$(fires)" > "$OUT/fires_boot.txt"

# JIT absorb: run one settle pass so the first SMALLQ fire's CuTeDSL compile is
# NOT inside a measured window (cache is bind-mounted + persisted anyway)
python3 /opt/dlami/nvme/c20prof/c20probe.py "$U" "$MODEL" 4 80 20 "$OUT/settle.json" 0 > "$OUT/settle.log" 2>&1
echo "$(fires)" > "$OUT/fires_settle.txt"
log "settle done fires=$(cat $OUT/fires_settle.txt)"

for Sd in $SEEDS; do
  log "WARM seed=$Sd"; snap warm_pre_s${Sd}
  python3 "$BENCH" --url "$U" --model "$MODEL" --api-key x \
    --rungs "$RUNGS" --requests-per-rung "$REQ" \
    --warmup-sessions 8 --cache-profile off --seed "$Sd" $SH \
    --out "$OUT/warm_seed${Sd}.json" > "$OUT/warm_seed${Sd}.log" 2>&1
  snap warm_post_s${Sd}
done
echo "$(fires)" > "$OUT/fires_warm.txt"
for Sd in $SEEDS; do
  log "COLD seed=$Sd"
  python3 "$BENCH" --url "$U" --model "$MODEL" --api-key x \
    --rungs "$RUNGS" --requests-per-rung "$REQ" \
    --warmup-sessions 0 --cache-profile off --prefix-bust-frac 1.0 --seed "$Sd" $SH \
    --out "$OUT/cold_seed${Sd}.json" > "$OUT/cold_seed${Sd}.log" 2>&1
done
echo "$(fires)" > "$OUT/fires_cold.txt"
log "TOOL c8"
python3 "$TOOLB" "$U" "$MODEL" 8 300 0.20 "$OUT/tool_c8.json" > "$OUT/tool_c8.log" 2>&1
log "TOOL c1"
python3 "$TOOLB" "$U" "$MODEL" 1 60 0.20 "$OUT/tool_c1.json" > "$OUT/tool_c1.log" 2>&1
snap final

# per-rung fires probe (volume-gate verification): expect deltas >0 at c1/c8, ==0 at c20
for CONC in 1 8 20; do
  F0=$(fires)
  python3 /opt/dlami/nvme/c20prof/c20probe.py "$U" "$MODEL" $CONC 60 15 "$OUT/fireprobe_c${CONC}.json" 0 > "$OUT/fireprobe_c${CONC}.log" 2>&1
  F1=$(fires)
  echo "c${CONC} fire_log_delta=$((F1-F0))" | tee -a "$OUT/fireprobe.txt"
done

# temp-0 determinism corpus (5 prompts) for cross-arm compare
for i in 1 2 3 4 5; do
  curl -s -m 60 $U/chat/completions -H 'Content-Type: application/json' -d '{
    "model":"'$MODEL'","temperature":0,"max_tokens":120,
    "messages":[{"role":"user","content":"Prompt '"$i"': Explain in exactly 3 short bullet points why the sky is blue. Then output the token END'"$i"'."}]}' \
    | python3 -c "import json,sys;print(json.load(sys.stdin)['choices'][0]['message']['content'])" > "$OUT/temp0_$i.txt" 2>&1
done

docker logs "$CN" > "$OUT/serve.log" 2>&1
grep "SMALLQ_GLOBAL fired" "$OUT/serve.log" | grep -oE "max_seqlen_q=[0-9]+" | sort | uniq -c > "$OUT/fire_q_hist.txt" || true
docker rm -f "$CN" >/dev/null 2>&1
touch "$OUT/$ARM.done"; log "DONE $ARM fires_total=$(grep -c 'SMALLQ_GLOBAL fired' $OUT/serve.log || true)"
