#!/usr/bin/env bash
set -euo pipefail

python3 -m pip install \
  torch==2.5.0+cu124 \
  --index-url https://mirrors.aliyun.com/pypi/simple \
  --extra-index-url https://download.pytorch.org/whl/cu124 \
  --timeout 120 --retries 3

python3 -m pip install \
  -r requirements.txt \
  --index-url https://mirrors.aliyun.com/pypi/simple \
  --timeout 120 --retries 2

python3 -c 'import torch; assert torch.cuda.is_available(); assert torch.cuda.device_count() >= 2; print(torch.__version__, torch.version.cuda, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'
