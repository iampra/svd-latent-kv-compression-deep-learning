#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
nvidia-smi
gpu_python="${GPU_PYTHON:-python3}"
"$gpu_python" -c 'import sys; assert (3,11) <= sys.version_info[:2] < (3,14), "Use Python 3.11, 3.12 or 3.13"'
"$gpu_python" -m venv .venv-brev
.venv-brev/bin/python -m pip install --upgrade pip
.venv-brev/bin/python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
.venv-brev/bin/python -m pip install -r requirements-research.txt numpy==2.5.4
.venv-brev/bin/python -c 'import torch; assert torch.cuda.is_available(), "CUDA driver/wheel mismatch"; print(torch.__version__, torch.cuda.get_device_name(0))'
mkdir -p results/research/gpu
.venv-brev/bin/python -m pytest tests -q 2>&1 | tee results/research/gpu/setup-tests.log
.venv-brev/bin/python -m pip freeze > results/research/gpu/environment-packages.txt
