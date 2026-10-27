#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
nvidia-smi
python3 -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,14), "Use Python 3.11, 3.12 or 3.13"'
python3 -m venv .venv-brev
.venv-brev/bin/python -m pip install --upgrade pip
.venv-brev/bin/python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
.venv-brev/bin/python -m pip install -r requirements-llama-data.txt pandas==3.1.0 numpy==2.5.4
.venv-brev/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA driver/wheel mismatch"; print(torch.__version__, torch.cuda.get_device_name(0))'
.venv-brev/bin/python -m pytest tests/llama/test_adapter.py tests/llama/test_shared_adapter.py tests/llama/test_gpu_pilot.py tests/allocation -q
mkdir -p results/research/brev-gpu
.venv-brev/bin/python -m pip freeze > results/research/brev-gpu/environment-packages.txt
