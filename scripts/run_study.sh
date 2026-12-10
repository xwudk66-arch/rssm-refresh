#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: bash scripts/run_study.sh OUTPUT_ROOT UNIX_DEADLINE" >&2
  exit 2
fi

export RSSM_COMMIT="${RSSM_COMMIT:-$(git rev-parse HEAD)}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"

root="$1"
deadline="$2"
mkdir -p "$root"
python_bin="${PYTHON_BIN:-python3}"

{
  echo "project_commit=$RSSM_COMMIT"
  echo "timestamp_utc=$(date -u +%FT%TZ)"
  uname -a
  "$python_bin" - <<'PY'
import torch
print(f"python_torch={torch.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"gpu_count={torch.cuda.device_count()}")
PY
  nvidia-smi
} > "$root/system.txt"
"$python_bin" -m pip freeze > "$root/pip-freeze.txt"

"$python_bin" -u -m refresh.launch \
  --root "$root" \
  --deadline "$deadline" \
  --gpus 0 1 2>&1 | tee "$root/launcher.log"
