# Sequential execution supplement, October 26

November 9 GPU handoff supersedes the execution instructions below: the user
requested pending model experiments on GPU. The local CPU queue was stopped
with checkpoints preserved. Use ../GPU_AGENT_HANDOFF.md. CPU resumption now
requires the explicit archival `--allow-cpu` flag; do not resume it by default.

November 9 update: all 17 full OPT-125M conditions completed. The original
eight-rank Qwen study stopped at its runtime guard before compressed outcomes.
See QWEN_RUNTIME_AMENDMENT.md: the active continuation uses a new quarter-step
rank grid, retains 128 documents and three seeds, and keeps the deadline guard.
The original eight-rank run remains incomplete. Completed jobs are skipped on
queue restart; their results are preserved.

October 27 update: continue CPU-only. The proposed Brev session was not
provisioned because GPU credits/access were unavailable. The CPU queue remains
active, currently running full OPT-125M; GPU preparation is dormant.

The frozen task plan remains CPU_COMPLETION_PLAN.md, launched at commit fb8b0e3.
This supplement specifies subsequent jobs without changing that study.

Execution queue: four-condition Math task study, half-storage full WikiText,
full FP32 OPT-125M, then full FP32 Qwen2.5-0.5B. Each full small-model study uses
three seeds, 128 documents of 1024 tokens, the eight-prefix rank grid and all
WikiText/PIQA/ARC examples. Qwen uses exact equal-budget allocation; OPT retains
the teammate's allocation protocol and records rank slack. Do not conflate them.
Qwen calibration must fit before November 17 with a 50% runtime margin, leaving
time for evaluations and reporting. Failure of a numerical gate stops its run.
These complete protocols on small checkpoints complement the bounded 1.5B
reasoning/multimodal studies; they cannot establish large-model scalability.

The OPT CPU forecast is recorded before its sweep; Qwen's larger workload has
an explicit deadline guard. These are forecasts, not guaranteed completion times.
The same machine must remain awake for local jobs to advance. Windows shutdown
interrupts them; completed sensitivity rows and condition outputs are resumable.

Status: `Get-Content .\results\research\cpu-queue\state.json`.
Logs: results/research/cpu-queue and results/research/task-followup.
Resume after inspecting any failure and confirming no queue is active:
` .\.venv\Scripts\python.exe -m research.cpu_queue `.
A stale queue.lock records its PID; inspect that PID before removing the lock.
No scheduler or cloud job has been created; this is a local Windows process.
