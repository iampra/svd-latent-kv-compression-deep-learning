# Summary: session 20261127T202445Z

**Outcome: no new scientific GPU result. The GPU guard stopped the first benchmark,
and batching was rejected with the evidence already in hand.**

* **Optimisation decision:** keep the legacy calibration scorer. Resident batch 1
  and batch 2 ran at 0.989x and 0.988x legacy speed (~5,160 tokens/s for all) in
  the full-rank Math case; batch 2 also left only 0.70 GiB VRAM free. The
  pre-registered gate (>=10% in every case) is already failed. No end-to-end change.
* **Stop reason:** GPU guard trip at 2026-11-27T20:26:07Z (87 C, 89 C; threshold 85 C).
  The fan now ramps (to 86%) and clocks hold ~1.6-1.7 GHz, but at ~395 W the GPU
  heated 54 -> 89 C in ~60 s. Under the project's 85 C rule, sustained work cannot
  run on this host as configured. **All GPU work is stopped; no process remains.**
* **Cutoff:** no approved UTC cutoff was provided; no long run was started.
* **Llama:** blocked. No Hugging Face token is readable on this host (401 on the
  pinned config for 1B and 3B). FP32 Llama-3.2-3B is expected to exceed 12 GB.

## Job status (details: [status.json](status.json))

| Complete (audited) | Partial | Blocked | Deferred |
|---|---|---|---|
| pilots qwen05/math15/distill15/qwen15; `full_qwen05`; OPT-2.7B (imported, satisfies `opt27`) | `full_math15` (original checkout: 9 baseline metrics, 412/1,176 seed-0 trials); batching benchmark (1/4 cases) | `full_qwen3` (12 GB); `full_llama1` (access); `full_llama3` (access + 12 GB); memory/reasoning/activation for Math and distill (need full studies); external baseline, native MLA, labeled video QA, independent reproduction, human review | `full_distill15`, `memory_qwen05`, `audio_manifest`, `audio_multispeaker`, `video_length_control`, `full_qwen15` |

Validators passed (saved-outcome scope on this host). Reports: [SESSION](SESSION.md),
[PROFILE](PROFILE.md), [BENCHMARKS](BENCHMARKS.md), [DECISIONS](DECISIONS.md),
[EXECUTION](EXECUTION.md), [CONTRIBUTIONS](CONTRIBUTIONS.md),
[whole-project report](../../../project-report/WHOLE_PROJECT_REPORT.md).

## Exact continuation

Prerequisites for the GPU owner on `Fumetsu`, in this order:

```bash
# 1. Make gated access readable on THIS host, then confirm.
hf auth login
hf auth whoami
hf download meta-llama/Llama-3.2-1B config.json --revision 4e20de362430cd3b72f300e6b0f18e50e7166e08

# 2. Decide cooling/power. The agent must not change hardware settings; an owner-chosen
#    power cap is one option (e.g. `sudo nvidia-smi -pl 250`), which changes timings
#    and must then be recorded and labeled. Do not raise the 85 C guard threshold.

# 3. Give the agent an approved absolute UTC cutoff.
```

Then resume core work (Math from its checkpoint, then distill) in the **original**
checkout, keeping its Python and receipt, with the guard run by absolute path:

```bash
cd /home/iec/users/yash/personal/kv-research
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1
nohup setsid .venv-brev/bin/python \
  /home/iec/users/yash/personal/kv-gpu-continue/scripts/gpu_guard.py \
  --log logs/guard-core-$(date -u +%Y%m%dT%H%M%SZ).csv -- \
  .venv-brev/bin/python -u -m research.gpu_queue --run --groups core \
  --max-hours <hours until the approved cutoff> >> logs/core-resume.log 2>&1 &
```

Only after that queue has exited (never two GPU workers at once), Llama-3.2-1B in
the continuation worktree with its own state directory:

```bash
cd /home/iec/users/yash/personal/kv-gpu-continue
P=/home/iec/users/yash/personal/kv-research/.venv-brev/bin/python
export CUBLAS_WORKSPACE_CONFIG=:4096:8 HF_HUB_DISABLE_XET=1
mkdir -p logs
nohup setsid $P scripts/gpu_guard.py --log results/research/gpu/guard-llama-$(date -u +%Y%m%dT%H%M%SZ).csv -- \
  $P -u -m research.gpu_queue --run --groups gated --include-gated \
  --state-dir results/research/gpu/session-llama --max-hours <hours> >> logs/llama.log 2>&1 &
# After full_llama1 is audited, stop with SIGINT to the queue PID: full_llama3 (FP32 3B)
# is expected to fail the 12 GB capacity check.
```

### Trading time for power without changing GPU settings (added after the session)

The host owner does not want GPU settings changed. `scripts/gpu_guard.py` now has
an optional thermostat: add `--pause-c 78 --resume-c 68` to the guard (before
`--`). At 78 C it SIGSTOPs every process under the managed job (including queue
workers in their own sessions); at 68 C it SIGCONTs them. Computation and results
are unchanged; only wall time grows. The 85/90 C hard stop is unchanged, and a
pause longer than `--max-pause-seconds` (default 1800) counts as a stop. Tested
(127 passed, including a real /proc stop/continue test) but **not yet validated on
the GPU**: first run a short guarded test to measure the duty cycle and slowdown.
Recorded per-trial `seconds` will include pauses; label them as thermostat timings.

If the guard trips again: do not retry. Inspect `state.json`, confirm no worker
remains, and report.

### Thermostat test (operator-launched, stopped by the operator)

`thermostat-test-20261127T205551Z`: guard with `--pause-c 78 --resume-c 68`,
2 s sampling, Math benchmark workload. Stopped by the operator via SIGINT to the
guard after 279 s (`operator_interrupt`; the paused job was continued and stopped
cleanly; nothing remained running). Working 32 s, paused 247 s: **12% duty cycle**
(~8x slower than full speed). Max 79 C; the 85 C stop was never approached. After
four short bursts the card stalled at 70-74 C while paused for ~4 minutes and did
not reach the 68 C resume point, i.e. cooling slows once the heatsink is
heat-soaked. Safe but too slow at these settings; a higher resume point (~72 C)
is untested. `thermostat-test-20261127T205524Z` is an earlier failed launch
(`research` module not found because of a shell `cd` mistake); no GPU work ran.

### Llama-3.2-1B attempts (operator-requested; stopped; job partial, not committed)

* Run 1 (`--pause-c 79 --resume-c 72`, standard 85 C guard): numerical gate passed;
  ~34% duty in the first 10 minutes with growing pauses and 83 C peaks. Stopped by the
  agent via SIGINT to switch guards. No metrics completed.
* Operator amendment: `scripts/gpu_guard_operator.py` (88 C two-sample stop, 90 C
  immediate, thermostat 83/76 C, approval recorded in the log). Run 2 resumed with
  reused hash-verified factors, paused once at 86 C and then stayed paused 547 s:
  **3% duty**. Stopped by the agent via SIGINT; queue saved state, lock removed.
* **Finding: freezing the job does not idle the GPU.** While the SIGSTOPped process
  holds its CUDA context the card stays in P0 at 1800 MHz drawing ~124 W at 0%
  utilization (vs ~22-28 W in P8 when no process holds the GPU), so it settles near
  80 C and never reaches the resume point. Once the process exited: P8, ~28 W,
  81 -> 73 C in 20 s. Pause/resume therefore cannot cool this card below ~80 C, and
  stop/restart cycling cannot finish a multi-minute evaluation condition within the
  ~45 s it takes to heat from idle to 85 C at full power. Logs: `results/research/gpu/session-llama/`.
* `full_llama1` outputs (factors, gate, manifest; no metrics) remain partial and
  uncommitted in this worktree.

### Option 1 run (ride firmware throttle) stopped for a probable fan fault

Operator chose to run like the earlier OPT/Qwen jobs (guard amendment 2: backstop at
94 C x5 samples / 95 C; commit `f9bc7c3`). Llama-3.2-1B resumed, completed the
`uncompressed` evaluation (~5.5 min) and started `half_storage`, at 92-93 C with
SW thermal slowdown active and clocks ~0.9-1.3 GHz (~195-230 W). The backstop never
fired. **Telemetry (`session-llama/telemetry-20261127T215056Z.csv`) shows the fan ramping to
87% and then reading 0% from 16:52:26 local, at 89 C under load, after which the
card climbed to 92-94 C.** After the agent stopped the run (SIGINT to the guard;
clean), the fan stayed at 0% from 89 to 79 C and returned to 85-91% at ~76 C. The
same 0% at 93 C occurred on November 10. This indicates a fan that cuts out under
sustained heat (or a fault in its reporting); software cannot tell which. The run
was stopped because 16 unattended hours with the fan possibly stopped risks the
host owner's hardware beyond what option 1 assumed. `full_llama1` remains partial
(`uncompressed` metric only), uncommitted.
