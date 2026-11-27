#!/usr/bin/env bash
cd /home/iec/users/yash/personal/kv-gpu-continue
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1 PYTHONPATH=/home/iec/users/yash/personal/kv-gpu-continue
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,fan.speed --format=csv -l 2 > results/research/gpu/session-llama/telemetry-20261127T213446Z.csv 2>&1 &
TP=$!
/home/iec/users/yash/personal/kv-research/.venv-brev/bin/python scripts/gpu_guard_operator.py --log results/research/gpu/session-llama/guard-20261127T213446Z.csv --stop-c 88 --pause-c 83 --resume-c 76 --interval 2 \
  --operator-approved "operator request in Claude session 2026-11-27; host-owner consent to be confirmed by operator" -- \
  /home/iec/users/yash/personal/kv-research/.venv-brev/bin/python -u -m research.gpu_queue --run --suite configs/research/gpu/suite_llama1.json --groups gated --include-gated \
  --state-dir results/research/gpu/session-llama --max-hours 1
echo "guard_exit=$?"
kill $TP
