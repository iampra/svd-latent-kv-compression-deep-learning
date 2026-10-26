# Reproduce the static deployment follow-up on Windows

This is an exploratory follow-up to the original pilot. Read STATIC_PLAN.md
before interpreting results. The report lives at
[`results/research/static-deployment/REPORT.md`](../results/research/static-deployment/REPORT.md).
Its timestamp identifies a snapshot; an in-progress report is not a completed
quality result. `supervisor.json` is local live job state, not scientific evidence.

From the repository root, using the existing research environment and factor cache:

```powershell
.\.venv\Scripts\python.exe -m research.export_static
if ($LASTEXITCODE -ne 0) { throw 'Export failed' }
.\.venv\Scripts\python.exe -m research.capture_static_data
.\.venv\Scripts\python.exe -m research.static_followup verify
if ($LASTEXITCODE -ne 0) { throw 'Numerical gate failed' }
.\.venv\Scripts\python.exe -m research.verify_static_long
if ($LASTEXITCODE -ne 0) { throw 'Full-context control failed' }
.\.venv\Scripts\python.exe -m research.static_followup memory
if ($LASTEXITCODE -ne 0) { throw 'Memory probes failed' }
.\.venv\Scripts\python.exe -m research.static_followup quality
if ($LASTEXITCODE -ne 0) { throw 'Quality evaluation failed' }
.\.venv\Scripts\python.exe -m research.static_audit --require-complete
.\.venv\Scripts\python.exe -m research.static_report
```

Do not start a second copy while the current job is active. Existing successful
memory repetitions and quality windows are reused. Keep the PC awake and connected
to power for the long CPU evaluation. The full three-condition WikiText-2 run
is expected to take several hours on this machine; no cloud resources are used.

`export_static` verifies existing bundle hashes or creates a shared FP32 trunk
and native/fixed-rank projection files under ignored `artifacts/static_inference/`.
Only about 6.4 GB is needed because unchanged model weights are shared on disk.
Direct static loading uses a meta scaffold and selected weights: it does not
load a full SVD and discard it after startup. This is a custom loader/format,
not a claim of ordinary Hugging Face `save_pretrained` compatibility.

The current background supervisor waits for the already-running quality parent,
resumes checkpointed work if that worker exits before completion, and generates
the report after all conditions finish. `supervisor.json` records its state and
PID. It does not change the allocations or promote partial outputs to completed
results. Its logs are retained if execution fails. A restart after reboot must
first verify that any recorded supervisor PID is no longer active and remove
only its stale lock, then rerun the commands above. No automatic power-setting
changes, scheduled task, paid API or cloud GPU were configured.

To cancel automatic recovery, stop the supervisor process identified in
`supervisor.json` first, then stop the evaluation process. Completed windows
remain saved. Stopping only the worker permits the supervisor to resume it.

The primary quality subset excludes every 1024-token block overlapping the
earlier 128-token pilot. The remaining full test set is secondary. The original
one-document calibration and post-hoc illustrative seed selection remain
limitations. PIQA/ARC, full calibration, reduced-precision GPU deployment and
independent human review are still separate pending work.
