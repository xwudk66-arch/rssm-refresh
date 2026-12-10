#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: bash scripts/run_study.sh OUTPUT_ROOT UNIX_DEADLINE" >&2
  exit 2
fi

export RSSM_COMMIT="${RSSM_COMMIT:-$(git rev-parse HEAD)}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
exec python3 -u -m refresh.launch \
  --root "$1" \
  --deadline "$2" \
  --gpus 0 1
