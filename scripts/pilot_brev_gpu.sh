#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/research/brev-gpu
.venv-brev/bin/python -u -m research.gpu_pilot --profile "${1:-qwen05}" 2>&1 | tee -a "results/research/brev-gpu/pilot-${1:-qwen05}.log"
