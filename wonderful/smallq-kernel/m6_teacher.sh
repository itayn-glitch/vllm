#!/usr/bin/env bash
# M5: teacher-set-v1 decision matrix for the SMALLQ arm.
# Exposure = ALL global prefill through the FA4 fp8-QK route (MAX_Q=1000000),
# strictly harsher than the shipped q<256 bucket (FA4-adjudication precedent:
# the fixture teacher-forces whole-prompt prefills, so the shipped bucket alone
# would barely fire). Collection in-process from the v531 image + my patched
# bind mounts, determinism envs = the recorded ts1 protocol. Matrix vs teacher
# with arms {triton=incumbent, armA=smallq-full, armB=ref armB}.
set -uo pipefail
D=/opt/dlami/nvme/smallq
W=/opt/dlami/nvme/fa4integ
IMG=gemma4-m7-together:dp-router-v531
G="${1:-5}"
TA_PATH=/opt/build/gemma-vllm/vllm/v1/attention/backends/triton_attn.py
ENVS_PATH=/opt/build/gemma-vllm/vllm/envs.py
OPS_DIR=/opt/build/gemma-vllm/vllm/v1/attention/ops
OUT=$D/ts_smallq_bf16; rm -rf $OUT; mkdir -p $OUT
log(){ echo "[$(date -u +%H:%M:%S)] $*" | tee -a $D/out/m6q.log; }

docker rm -f smallq-ts-bf16 >/dev/null 2>&1
docker run --name smallq-ts-bf16 --gpus "\"device=$G\"" --entrypoint python3 \
  -e VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D=1 -e VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS=16 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS=120 \
  -e VLLM_WONDERFUL_FLASH_GLOBAL=1 -e VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q=32 \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL=1 -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q=32 \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE=bf16 \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q=1000000 \
  -e PYTHONPATH=/opt/fa4 \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLE=1 -e FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/cutecache \
  -v /opt/dlami/nvme/models/gemma4-fp8:/models/gemma4-fp8:ro \
  -v $W/collect.py:/opt/collect.py:ro \
  -v $W/ts1/teacher:/out/teacher:ro \
  -v $OUT:/out/armA \
  -v $D/patched/triton_attn.py:$TA_PATH:ro \
  -v $D/patched/envs.py:$ENVS_PATH:ro \
  -v $D/smallq_global_prefill.py:$OPS_DIR/smallq_global_prefill.py:ro \
  -v /opt/dlami/nvme/v6build/ctx531/fa4:/opt/fa4:ro \
  -v $D/cutecache_c:/cutecache \
  $IMG /opt/collect.py armA /out/armA /out/teacher/prompts.jsonl /out/teacher \
  > $D/out/m6q_collect.log 2>&1
RC=$?
docker logs smallq-ts-bf16 2>&1 | grep -ci "SMALLQ_GLOBAL fired" > $D/out/m6q_fires.txt || true
docker rm -f smallq-ts-bf16 >/dev/null 2>&1
log "collection rc=$RC files=$(ls $OUT | wc -l) fire_log_lines=$(cat $D/out/m6q_fires.txt)"
[ "$RC" = "0" ] || { log "COLLECTION FAILED"; tail -30 $D/out/m6q_collect.log >> $D/out/m6q.log; exit 1; }

# determinism double-pass on 3 prompts? full protocol reruns whole collection —
# do a full second pass for bitwise determinism (protocol requirement)
OUT2=$D/ts_smallq_bf162; rm -rf $OUT2; mkdir -p $OUT2
docker rm -f smallq-ts-bf162 >/dev/null 2>&1
docker run --name smallq-ts-bf162 --gpus "\"device=$G\"" --entrypoint python3 \
  -e VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D=1 -e VLLM_WONDERFUL_TRITON_ATTN_DECODE_SEGMENTS=16 \
  -e CUBLAS_WORKSPACE_CONFIG=:4096:8 \
  -e VLLM_WONDERFUL_TRITON_ATTN_SMALL_Q_3D_ROWS=120 \
  -e VLLM_WONDERFUL_FLASH_GLOBAL=1 -e VLLM_WONDERFUL_FLASH_GLOBAL_MIN_Q=32 \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL=1 -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MIN_Q=32 \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MODE=bf16 \
  -e VLLM_WONDERFUL_SMALLQ_GLOBAL_MAX_Q=1000000 \
  -e PYTHONPATH=/opt/fa4 \
  -e FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLE=1 -e FLASH_ATTENTION_CUTE_DSL_CACHE_DIR=/cutecache \
  -v /opt/dlami/nvme/models/gemma4-fp8:/models/gemma4-fp8:ro \
  -v $W/collect.py:/opt/collect.py:ro \
  -v $W/ts1/teacher:/out/teacher:ro \
  -v $OUT2:/out/armA \
  -v $D/patched/triton_attn.py:$TA_PATH:ro \
  -v $D/patched/envs.py:$ENVS_PATH:ro \
  -v $D/smallq_global_prefill.py:$OPS_DIR/smallq_global_prefill.py:ro \
  -v /opt/dlami/nvme/v6build/ctx531/fa4:/opt/fa4:ro \
  -v $D/cutecache_c:/cutecache \
  $IMG /opt/collect.py armA /out/armA /out/teacher/prompts.jsonl /out/teacher \
  > $D/out/m6q_collect2.log 2>&1
docker rm -f smallq-ts-bf162 >/dev/null 2>&1
python3 - $OUT $OUT2 > $D/out/m6q_determinism.txt 2>&1 <<'EOF'
import numpy as np, os, sys
a, b = sys.argv[1], sys.argv[2]
same = diff = 0
for f in sorted(os.listdir(a)):
    if not f.endswith(".npz"): continue
    x, y = np.load(os.path.join(a, f)), np.load(os.path.join(b, f))
    ks = set(x.files) & set(y.files)
    eq = all(np.array_equal(x[k], y[k]) for k in ks)
    same += eq; diff += (not eq)
    if not eq: print("DIFF", f)
print(f"DETERMINISM same={same} diff={diff}")
EOF
log "$(tail -1 $D/out/m6q_determinism.txt)"

# matrix: teacher + triton(incumbent) + armA=smallq + armB=ref
MROOT=$D/tsmatrix; rm -rf $MROOT; mkdir -p $MROOT
cp -r $W/ts1/teacher $MROOT/teacher
cp -r $W/ts1/triton  $MROOT/triton
cp -r $W/ts1/armB    $MROOT/armB
cp -r $OUT           $MROOT/armA
python3 $W/matrix.py $MROOT > $D/out/m6q_matrix.log 2>&1
log "matrix done"
grep -E "top-?1|top1|agree|KL|flip" $D/out/m6q_matrix.log | head -20 | tee -a $D/out/m6q.log

S3=s3://gemma-ttfs-code-staging-947073313802/results/smallq-kernel/M6-bf16/teacher
aws s3 cp $D/out/m6q.log $S3/m6q.log --region us-east-1 --only-show-errors
aws s3 cp $D/out/m6q_matrix.log $S3/m6q_matrix.log --region us-east-1 --only-show-errors
aws s3 cp $D/out/m6q_determinism.txt $S3/m6q_determinism.txt --region us-east-1 --only-show-errors
aws s3 cp $MROOT/MATRIX.json $S3/MATRIX_smallq_bf16.json --region us-east-1 --only-show-errors
touch $D/out/M6Q_DONE; log "M6Q_DONE"
