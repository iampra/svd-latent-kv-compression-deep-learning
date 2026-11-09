#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8
exec .venv-brev/bin/python -u -m research.gpu_queue "$@"
