#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: bash scripts/run_review_followup.sh CHECKPOINT_ROOT OUTPUT_ROOT" >&2
  exit 2
fi

CHECKPOINT_ROOT="$(realpath "$1")"
OUTPUT_ROOT="$(realpath -m "$2")"
PYTHON_BIN="${PYTHON_BIN:-python}"
mkdir -p "$OUTPUT_ROOT"
if find "$OUTPUT_ROOT" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
  echo "Output root must be empty: $OUTPUT_ROOT" >&2
  exit 2
fi

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export CUBLAS_WORKSPACE_CONFIG=:4096:8

python_info="$OUTPUT_ROOT/runtime.txt"
"$PYTHON_BIN" - <<'PY' > "$python_info"
import torch
import gymnasium, minigrid, numpy
print(f"torch={torch.__version__}")
print(f"cuda_runtime={torch.version.cuda}")
print(f"cuda_available={torch.cuda.is_available()}")
print(f"gpu_count={torch.cuda.device_count()}")
print(f"gymnasium={gymnasium.__version__}")
print(f"minigrid={minigrid.__version__}")
print(f"numpy={numpy.__version__}")
if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
    raise SystemExit("Follow-up requires two visible CUDA GPUs")
PY
"$PYTHON_BIN" -m pip freeze > "$OUTPUT_ROOT/pip-freeze.txt"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv > "$OUTPUT_ROOT/hardware.csv"
if git -C "$(dirname "$0")/.." rev-parse HEAD > "$OUTPUT_ROOT/project_commit.txt" 2>/dev/null; then
  :
else
  printf 'unavailable; see code_sha256 in each job.json\n' > "$OUTPUT_ROOT/project_commit.txt"
fi
date -u +%FT%TZ > "$OUTPUT_ROOT/start_utc.txt"

run_one() {
  local mode="$1" seed="$2" gpu="$3"
  local log="$OUTPUT_ROOT/${mode}-${seed}.log"
  CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON_BIN" -u -m refresh.review_experiment \
    "$mode" --root "$CHECKPOINT_ROOT" --out "$OUTPUT_ROOT" --seed "$seed" \
    > "$log" 2>&1
}

# Corrected runs share the same CUDA and software configuration; two run in parallel.
run_one corrected 0 0 & p0=$!
run_one corrected 1 1 & p1=$!
set +e
wait "$p0"; s0=$?
wait "$p1"; s1=$?
set -e
if (( s0 != 0 || s1 != 0 )); then exit 1; fi
run_one corrected 2 0

# Re-evaluate the historical checkpoints on this runtime as a matched panel.
run_one historical 0 0 & p0=$!
run_one historical 1 1 & p1=$!
set +e
wait "$p0"; s0=$?
wait "$p1"; s1=$?
set -e
if (( s0 != 0 || s1 != 0 )); then exit 1; fi
run_one historical 2 0

"$PYTHON_BIN" scripts/summarize_review_experiment.py "$OUTPUT_ROOT"
"$PYTHON_BIN" scripts/validate_review_experiment.py "$OUTPUT_ROOT" \
  --checkpoint-root "$CHECKPOINT_ROOT"
"$PYTHON_BIN" scripts/plot_review_experiment.py "$OUTPUT_ROOT"
sha256sum "$OUTPUT_ROOT"/historical/seed-*/cycle-*.json \
          "$OUTPUT_ROOT"/corrected/seed-*/record.json \
          "$OUTPUT_ROOT"/group_summary.csv "$OUTPUT_ROOT"/seed_summary.csv \
          "$OUTPUT_ROOT"/validation.json \
          "$OUTPUT_ROOT"/figures/fig6_followup_sensitivity.png \
  > "$OUTPUT_ROOT/SHA256SUMS.txt"
date -u +%FT%TZ > "$OUTPUT_ROOT/complete_utc.txt"
