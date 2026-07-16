#!/bin/bash
set -euo pipefail

lane="${1:-/opt/dlami/nvme/fp8-attn-quant-methods-20260716}"
owner="codex-fp8-attn-quant-methods-20260716"

test "$(cat /opt/dlami/nvme/gpu-locks/gpu3/OWNER)" = "$owner"
export CUDA_VISIBLE_DEVICES=3
export PYTHONDONTWRITEBYTECODE=1
export CUTE_DSL_CACHE_DIR="$lane/cute-cache"
mkdir -p "$CUTE_DSL_CACHE_DIR" "$lane/results"

python3 "$lane/evidence/fp8q/hadamard_exp.py" "$lane/evidence/fp8q/cap" \
  > "$lane/results/hadamard-repro.log" 2>&1

LANE="$lane" python3 - <<'PY' > "$lane/results/m10b-repro.log" 2>&1
import os

lane = os.environ["LANE"]
path = f"{lane}/src/m10b_test.py"
source = open(path, encoding="utf-8").read()
source = source.replace("/opt/dlami/nvme/smallq/fa4k", f"{lane}/src/fa4k")
exec(compile(source, path, "exec"), {"__name__": "__main__", "__file__": path})
PY

LANE="$lane" python3 - <<'PY' > "$lane/results/m10c-repro.log" 2>&1
import os

lane = os.environ["LANE"]
path = f"{lane}/src/m10c_test.py"
source = open(path, encoding="utf-8").read()
source = source.replace("/opt/dlami/nvme/smallq/fa4k", f"{lane}/src/fa4k")
exec(compile(source, path, "exec"), {"__name__": "__main__", "__file__": path})
PY

LANE="$lane" python3 - <<'PY' > "$lane/results/armb-native-repro.log" 2>&1
import os

lane = os.environ["LANE"]
path = f"{lane}/src/m2_gate.py"
source = open(path, encoding="utf-8").read()
source = source.replace("/opt/dlami/nvme/v6build/ctx/fa4", f"{lane}/src/fa4k")
source = source.replace(
    "/opt/dlami/nvme/smallq/out/m2_gate.json",
    f"{lane}/results/armb-native-repro.json",
)
exec(compile(source, path, "exec"), {"__name__": "__main__", "__file__": path})
PY

echo FP8_ATTN_GPU3_REPRO_DONE
