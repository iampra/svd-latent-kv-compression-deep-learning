#!/usr/bin/env bash
set -euo pipefail
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$(dirname "$0")/.."
mkdir -p results/research/gpu
.venv-brev/bin/python -u -m research.gpu_pilot --profile "${1:-qwen05}" 2>&1 | tee -a "results/research/gpu/pilot-${1:-qwen05}.log"
