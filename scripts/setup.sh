#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-python3}"
ENV_DIR="${ENV_DIR:-.venv}"

"$PYTHON_BIN" -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip
python -m pip install torch==2.5.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt

python - <<'PY'
import torch

assert torch.__version__ == "2.5.0+cu124", torch.__version__
assert torch.cuda.is_available(), "CUDA is unavailable"
print(f"PyTorch {torch.__version__}; CUDA {torch.version.cuda}; GPUs {torch.cuda.device_count()}")
PY
