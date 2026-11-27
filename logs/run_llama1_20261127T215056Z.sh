#!/usr/bin/env bash
# Operator option 1 (2026-11-27): ride the card's firmware throttle; guard is a 94/95 C backstop. Bound: 16 h.
cd /home/iec/users/yash/personal/kv-gpu-continue
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1 PYTHONPATH=/home/iec/users/yash/personal/kv-gpu-continue
nvidia-smi --query-gpu=timestamp,temperature.gpu,clocks.sm,power.draw,utilization.gpu,memory.used,fan.speed,clocks_throttle_reasons.sw_thermal_slowdown --format=csv -l 10 > results/research/gpu/session-llama/telemetry-20261127T215056Z.csv 2>&1 &
TP=$!
/home/iec/users/yash/personal/kv-research/.venv-brev/bin/python scripts/gpu_guard_operator.py --log results/research/gpu/session-llama/guard-20261127T215056Z.csv --stop-c 94 --consecutive 5 --immediate-c 95 --interval 2 \
  --operator-approved "operator chose option 1 in Claude session 2026-11-27 (ride firmware throttle like earlier OPT/Qwen runs); host-owner consent not independently confirmed" -- \
  /home/iec/users/yash/personal/kv-research/.venv-brev/bin/python -u -m research.gpu_queue --run --suite configs/research/gpu/suite_llama1.json --groups gated --include-gated \
  --state-dir results/research/gpu/session-llama --max-hours 16
echo "guard_exit=$?"
kill $TP
