#!/usr/bin/env bash
# OPTIONAL, LOCAL-HOST ONLY. The intended host is the Brev L40S instance, which uses the
# original command: bash scripts/run_pending_gpu.sh --run --groups all --max-hours <approved>
# (see GPU_AGENT_HANDOFF.md). Nothing in configs/ or the original scripts depends on this file.
#
# Local 12 GB RTX 3080 Ti campaign (November 9 handoff): run the frozen GPU suite in
# phases so one failed or over-long group does not block the rest. Each phase is a
# separate run_pending_gpu.sh invocation bounded by its own cap and by an absolute
# stop time that leaves reporting time before the November 20 deadline. The queue
# still enforces dependencies, artifact audits and resume receipts; rerunning a
# phase resumes its checkpoints. Order: certain/cheaper studies first, open-ended
# reasoning generation last.
#
# Revision, November 10: the GPU ran under sustained software thermal slowdown
# (92 C, ~600 MHz SM clock), roughly halving throughput versus the pilots. The core
# phase (first invocation, 40 h cap) is resumed rather than restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1
stop_at=$(date -u -d "${GPU_STOP_AT:-2026-11-18T23:00:00Z}" +%s)
lock=results/research/gpu/session/queue.lock
while [ -e "$lock" ]; do sleep 30; done
phase() {
  local left=$(( (stop_at - $(date -u +%s)) / 3600 ))
  [ "$left" -lt 1 ] && { echo "[$(date -u +%FT%TZ)] stop time reached; skipping groups=$1"; return; }
  local hours=$(( left < $2 ? left : $2 ))
  echo "[$(date -u +%FT%TZ)] phase groups=$1 max_hours=$hours"
  bash scripts/run_pending_gpu.sh --run --groups "$1" --max-hours "$hours"
  echo "[$(date -u +%FT%TZ)] phase groups=$1 exit=$?"
}
phase core,systems 40
phase activation,multimodal 24
phase text_extended 36
phase reasoning 200
echo "[$(date -u +%FT%TZ)] campaign finished"
