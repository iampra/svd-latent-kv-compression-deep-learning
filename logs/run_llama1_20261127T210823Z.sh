#!/usr/bin/env bash
cd /home/iec/users/yash/personal/kv-gpu-continue
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1 PYTHONPATH=/home/iec/users/yash/personal/kv-gpu-continue
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,fan.speed --format=csv -l 2 > results/research/gpu/session-llama/telemetry-20261127T210823Z.csv 2>&1 &
TP=$!
/home/iec/users/yash/personal/kv-research/.venv-brev/bin/python scripts/gpu_guard.py --log results/research/gpu/session-llama/guard-20261127T210823Z.csv --interval 2 --hot-interval 2 --pause-c 79 --resume-c 72 -- \
  /home/iec/users/yash/personal/kv-research/.venv-brev/bin/python -u -m research.gpu_queue --run --suite configs/research/gpu/suite_llama1.json --groups gated --include-gated \
  --state-dir results/research/gpu/session-llama --max-hours 1
echo "guard_exit=$?"
kill $TP
