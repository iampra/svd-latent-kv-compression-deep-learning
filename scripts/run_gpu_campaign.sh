#!/usr/bin/env bash
# Local 12 GB RTX 3080 Ti campaign (November 9 handoff): run the frozen GPU suite in
# phases so one failed or over-long group does not block the rest. Each phase is a
# separate run_pending_gpu.sh invocation with its own wall-clock bound; the queue
# itself still enforces dependencies, artifact audits and resume receipts.
# Order: certain/cheaper studies first, open-ended reasoning generation last.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1
lock=results/research/gpu/session/queue.lock
while [ -e "$lock" ]; do sleep 30; done
phase() {
  echo "[$(date -u +%FT%TZ)] phase groups=$1 max_hours=$2"
  bash scripts/run_pending_gpu.sh --run --groups "$1" --max-hours "$2"
  echo "[$(date -u +%FT%TZ)] phase groups=$1 exit=$?"
}
phase core,systems 40
phase activation,multimodal 20
phase text_extended 25
phase reasoning 85
echo "[$(date -u +%FT%TZ)] campaign finished"
