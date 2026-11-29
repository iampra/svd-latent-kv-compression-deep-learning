# GPU execution and whole-project reporting handoff

You are taking over the KV-compression research project on branch
`research/kv-compression-reasoning-multimodal`. Read this file before running it.
The submission deadline supplied by the user is **November 20, 2026**.

Current execution decision (November 10): use the friend's existing RTX 3080 Ti;
do not provision or spend Brev credits for this campaign. For autonomous
optimization and continuation on that host, use
`GPU_OPTIMIZATION_AGENT.md` on branch `research/gpu-throughput-3080ti`.
It defines profiling, evidence-based decisions, validated implementation,
continuation of feasible pending experiments, and final reporting. Its initial
benchmark is described in `research/THROUGHPUT_PLAN.md`; a production optimization
is not enabled yet. Use a separate worktree to preserve the partial Math job's
source receipt. The Brev instructions below are historical fallback context,
not the active execution plan.
The active 3080 Ti path uses `scripts/gpu_guard.py` for every GPU command;
read its stop behavior in `GPU_OPTIMIZATION_AGENT.md` before launching work.

## Final state: November 29, 2026 (experimentation closed; read first)

* **`full_llama1` complete and audited on a Colab NVIDIA L4** (FP32, TF32 off,
  standard 85 C guard, peak 80 C; 134 CUDA tests passed). Loss-aware beats energy and
  uniform at 75/50/25% in PPL and tasks for all seeds (PPL 11.8/21.9/374 vs energy
  13.9/54.6/808; native 11.0). Evidence: `results/research/gpu/full_llama1/`,
  logs in `results/research/gpu/session-llama-colab/`, notebook `colab/run_llama1_colab.ipynb`.
  Commits `3019621`/`3d0ad99` say "Colab A100 run"; the hardware is L4 (see `execution.json`).
* **The friend's RTX 3080 Ti (`Fumetsu`) should not run sustained jobs:** guard trip on
  Nov 27 and a probable fan fault (fan reads 0% at ~89 C under load). Its partial
  `full_llama1` attempt was moved to `../kv-llama1-fumetsu-partial/` (not evidence).
* **The operator closed experimentation.** Not run: full Math-1.5B and Distill-1.5B,
  and every study that depends on them, memory probes, multimodal follow-ups, Qwen1.5B.
  Blocked: Qwen2.5-3B and Llama-3.2-3B (12 GB; on an L4 the forecast gate
  `forecast x1.5 < 48 h` is expected to fail for 3B, ~44 h estimated).
  External, MLA, video-QA and human tasks are unchanged.
* To restart Math or Distill on Colab, copy the Llama notebook pattern
  (one-job suite with the dependency removed, new state directory, same GPU type
  for every resume); expect ~22-30 h and ~50-70 L4 compute units per study. The
  partial `full_math15` in `kv-research` can only resume on the same 3080 Ti runtime.
* Final reports: `results/research/project-report/WHOLE_PROJECT_REPORT.md` and
  `results/research/throughput/campaign/20261127T202445Z/SUMMARY.md` + `status.json`.

## Latest session: November 27, 2026 (read before the November 10 ledger below)

Branch `research/gpu-continuation-3080ti` (worktree
`/home/iec/users/yash/personal/kv-gpu-continue`) = `gpu-throughput-3080ti` +
`origin/main`. Session folder and continuation commands:
[`results/research/throughput/campaign/20261127T202445Z/SUMMARY.md`](results/research/throughput/campaign/20261127T202445Z/SUMMARY.md).

* **No new scientific GPU result.** CUDA tests 123 passed, 0 skipped.
* **Batching rejected; legacy scorer kept.** Full-rank Math case: resident batch
  1/2 at 0.989x/0.988x legacy; batch 2 leaves 0.70 GiB VRAM. The ">=10% in every
  case" gate already fails. Profiling, reversed-order and sustained runs not done.
* **GPU guard stop** at 2026-11-27T20:26:07Z (87, 89 C). Fans now ramp and clocks
  hold ~1.6-1.7 GHz, but at ~395 W the card reaches 85 C in ~45 s. Sustained work
  needs an owner cooling/power decision; do not raise the 85 C threshold.
* **Llama blocked at the time (resolved Nov 27-28; see Final state):** no Hugging Face token readable on this host (401 for 1B and 3B
  pinned configs). FP32 Llama-3.2-3B (~12.8 GB weights) is expected to exceed 12 GB.
* **No approved UTC cutoff** was provided; obtain one before any long run.
* `full_math15` remains partial and untouched in `kv-research` (412/1,176 seed-0
  trials). Resume it there with its own Python and receipt, wrapped by this
  branch's `scripts/gpu_guard.py` by absolute path (commands in SUMMARY.md).
* Whole-project narrative: `results/research/project-report/WHOLE_PROJECT_REPORT.md`.
  The committed `artifact_validation.json` (original host, factors verified) was
  kept; this host's weaker saved-outcome audits are in the session folder.

## Status ledger (updated November 10, 2026, after the GPU campaign was stopped)

### Historical Brev L40S plan (inactive)

The original handoff was written for a
**Brev (MassedCompute) instance with one L40S 48 GB GPU, ~72 GB RAM, 12 CPUs,
625 GB SSD**, selected at the historical $1.06/hour no-stop/start offer (see
`research/BREV_GPU_PLAN.md`; confirm current price/terms, credits and an
operator-approved budget before provisioning; never change billing or provision
extra machines). **No configuration or existing script was changed for the
local session:** `configs/research/gpu/*.json`, `suite.json`,
`scripts/setup_brev_gpu.sh`, `scripts/pilot_brev_gpu.sh`,
`scripts/run_pending_gpu.sh` and all pre-existing Python are byte-identical to
the November 9 handoff commit (`20296eb`). The only additions are two reporting
modules (`research/opt_paired.py`, `research/report_supplement.py`) and an
optional local helper (`scripts/run_gpu_campaign.sh`).

Original commands for that inactive Brev path are retained for provenance
(unchanged; do not run for the current friend's-GPU campaign):

```bash
git clone --branch research/kv-compression-reasoning-multimodal \
  https://github.com/iampra/svd-latent-kv-compression-deep-learning.git
cd svd-latent-kv-compression-deep-learning
git fetch origin && git status --short && git rev-parse HEAD
nvidia-smi
bash scripts/setup_brev_gpu.sh            # GPU_PYTHON=python3.12 ... if python3 is unsupported
bash scripts/run_pending_gpu.sh --groups all                     # plan only
tmux new -s kv-gpu
bash scripts/run_pending_gpu.sh --run --groups all --max-hours <approved hours>
# (optional single pilot: bash scripts/pilot_brev_gpu.sh qwen05)
.venv-brev/bin/python -m research.project_report
.venv-brev/bin/python -m research.gpu_archive --output /home/ubuntu/workspace/kv-gpu-results.tar.gz
# copy archive + .sha256 back, verify with research.gpu_archive --verify, then delete the instance
```

On the L40S, the committed GPU outputs below are recognised by the queue's
artifact audit and skipped; everything else runs. `pilot_qwen3`/`full_qwen3`
should fit there (FP32 Qwen2.5-3B needs ~12.4 GB of weights). Profile actual
throughput with the pilots rather than reusing the 3080 Ti timings.

### What actually ran instead (one-off local session)

No Brev instance was provisioned. On November 9-10 the user ran a first GPU
session on their own Linux host (`Fumetsu`): **NVIDIA RTX 3080 Ti, 12 GB
(11.64 GiB usable), 62 GB RAM, driver 570.211.01, Torch 2.10.0+cu128, Python
3.12.7**. Outputs record that hardware in `pilot.json`/`execution.json`/
`manifest.json`; label them as RTX 3080 Ti evidence, not L40S evidence. Only
fully completed and audited work was committed.

### Done and committed on this branch

| Item | Evidence | Notes |
|---|---|---|
| Teammate's **completed OPT-2.7B** FP16 GPU run (3 seeds, 17 conditions, WT2/PIQA/ARC) | `results/opt/opt-2p7b/`, merge commit `ec47c41` | The branch previously held only a mid-run snapshot (`52e3e5a`). Imported from the `yash` branch (`1e0d1b4`), same protocol as `configs/research/gpu/opt27.json`; **not rerun here**. Treat the suite's `opt27` job as satisfied by imported evidence and say so; it is not an independent rerun. (The queue will still try `opt27` on a new host because its output directory differs; skip it or label any rerun as a repeat.) |
| **Recovered OPT-1.3B/2.7B per-example evidence** | `results/opt/opt-{1p3b,2p7b}/per_example_recovered/` (+ `manifest.json`) | The ignored `per_example/` dumps still existed on the teammate's host. All 34 conditions reproduce tracked summary PPL and metrics accuracy exactly before import. Earlier docs calling these "missing" are now out of date. |
| Paired OPT contrasts and OPT report supplement | `research/opt_paired.py`, `research/report_supplement.py`, `results/research/analysis/opt_paired_contrasts.{csv,json}`, `results/research/project-report/OPT_SUPPLEMENT.md`, `.../figures/opt_*.png`, `.../opt_*.csv` | Conditional descriptive paired bootstrap (`research.common.paired_interval`). Key: OPT-1.3B loss beats energy at 50% on WT2/PIQA/ARC in every seed; OPT-2.7B loss loses to energy at 25% on every task and seed (additive surrogate under-predicts joint damage ~7-10x). |
| CUDA setup + tests (3080 Ti) | `results/research/gpu/setup-tests.log`, `environment-packages.txt` | **99 passed, 0 skipped** on CUDA. A new host must rerun and record its own. |
| Pilots `pilot_qwen05`, `pilot_math15`, `pilot_distill15`, `pilot_qwen15` (3080 Ti) | `results/research/gpu/pilot_*/` | All numerical gates passed. Forecast three-seed calibration on the 3080 Ti: qwen05 3.0 h; math15/distill15/qwen15 ~8.1 h each (unthrottled). Peak allocated ~3.1 GB (0.5B), ~7.1-8.0 GB (1.5B). |
| `pilot_qwen3` (**failed on 12 GB**) | `results/research/gpu/pilot_qwen3/` (no `pilot.json`), `session/pilot_qwen3.log` | CUDA OOM loading FP32 Qwen2.5-3B (11.25 of 11.64 GiB). Hardware limit of the 3080 Ti, not a code failure; do not quantize or substitute. Rerun on the L40S. |
| **`full_qwen05` complete** (3080 Ti), passes `research.gpu_audit.audit_job` | `results/research/gpu/full_qwen05/`, commit `a509af4` | 128 C4 docs x seeds 0/1/2, eighth-step grid, 18 conditions, all 292 WT2 windows, 1838 PIQA, 2376 ARC. PPL/native: loss 1.23-1.25x vs energy 2.67x (75%), 4.1-4.4x vs 211x (50%), 82-93x vs 290x (25%); loss beats energy at every budget/seed but does not preserve native quality; FP16 storage ~lossless. |
| Optional local phased launcher | `scripts/run_gpu_campaign.sh` | Written for the 12 GB local host only: runs the suite in phases (core+systems, activation+multimodal, text_extended, reasoning) with per-phase caps and an absolute stop time (`GPU_STOP_AT`, default 2026-11-18T23:00Z). Not needed on the L40S; the original `run_pending_gpu.sh --groups all` remains the primary command. |

### Stopped at handoff (NOT committed; partial evidence, local host only)

**Nothing is running.** All GPU work was stopped on November 10, 2026 at about
19:35 UTC at the user's request, to hand off and so the overheating local GPU
(see "Local host lessons") can be checked.

* `full_math15` is **partial** on the local host `Fumetsu` only (untracked),
  under `results/research/gpu/full_math15/`:
  - done: SVD factors (`factors/research/gpu/full_math15/`, ignored), numerical
    gate (`verification.json`), runtime forecast (`gpu_forecast.json`, passed),
    and metrics for uncompressed, half_storage, full_rank, uniform_b75/50/25 and
    energy_b75/50/25 (`metrics/`);
  - partial: seed-0 sensitivity sweep, 412 checkpointed trial rows over 52 units
    (`sensitivity_seed0.json`, rewritten after every trial);
  - not started: seeds 1 and 2, the nine loss-aware conditions, `results.json`,
    `completion.json`; log `results/research/gpu/session/full_math15.log`.
* **On the Brev instance (or any other host):** `full_math15` starts fresh from
  the same config. Never copy a partial directory between hosts or source versions.
* **Only if continuing on the same local host** (fix the cooling first): run the
  local launcher unchanged; the queue skips audited jobs, validates the
  `execution.json` resume receipt and continues seed 0 from its checkpoint:
  ```bash
  cd ~/users/yash/personal/kv-research   # local worktree on Fumetsu
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,fan.speed --format=csv
  nohup setsid bash scripts/run_gpu_campaign.sh >> logs/gpu_campaign.log 2>&1 &
  ```
  Measured remaining time there: ~12 h calibration + ~2 h loss evaluations at the
  throttled ~56 s/trial; roughly half if cooling is fixed. The resume receipt
  hashes every tracked `*.py`: do not edit tracked Python before a partial job
  completes, or it will refuse to resume. If code must change, preserve the
  partial directory, document an amendment and use a new output/config.
* **Stopping the queue correctly (any host):** stop the wrapper first if one is
  used, then send SIGINT to the queue (`kill -INT <queue pid>`); its handler
  terminates the job's process group, writes `state.json` and removes
  `queue.lock`. A plain SIGTERM/`pkill` kills the queue without cleanup: that
  happened in this session, leaving an orphaned `research.run_text` worker, a
  stale `queue.lock` and a stale "running" state, resolved by stopping the
  worker's process group and removing the lock only after confirming its
  recorded PID was dead.
* Before starting work, check: `cat results/research/gpu/session/state.json;
  ps -ef | grep -E "gpu_queue|run_gpu_campaign|research.run_"`. Never run two
  queues against one output tree, and never delete `queue.lock` while its PID is alive.
* `results/research/project-report/{REPORT.md,evidence_index.json,status.json}`
  are rewritten by the queue at the end of every invocation. The committed copies
  predate the GPU work; regenerate them only after the final runs finish.

### Pending: executable jobs not yet completed

Estimates are from the local RTX 3080 Ti (pilot-measured where stated, otherwise
rough). On the L40S, measure with the pilots first; do not assume these numbers.

| Job(s) | Depends on | Status / estimate (3080 Ti) |
|---|---|---|
| `full_math15` | `pilot_math15` (done) | Partial on local host only; ~14 h remaining throttled, ~7 h unthrottled. Fresh on a new host: ~11-13 h unthrottled. |
| `full_distill15` | `pilot_distill15` (done) | Not started. ~24 h throttled; ~11-13 h unthrottled. |
| `memory_qwen05`, `memory_math15`, `memory_distill15` | matching `full_*` | Not started. ~2 h total. |
| `activation_math15`, `activation_distill15` | `full_math15`, `full_distill15` | Not started. ~6 h each (rough). |
| `audio_manifest`, `audio_multispeaker`, `video_length_control` | none | Not started. ~3-4 h (rough). |
| `full_qwen15` | `pilot_qwen15` (done) | Not started. ~28 h throttled, ~13 h unthrottled. |
| `pilot_qwen3`, `full_qwen3` | - | **Needs the L40S (or another >=24 GB GPU).** Failed on 12 GB by design. |
| `reasoning_math15`, `reasoning_distill15` | `full_math15`, `full_distill15` | Not started. 1,800 generations each, up to 2,048 tokens; very roughly 30-160 h total on the 3080 Ti. Checkpointed per sample: report a budget stop as partial, never as accuracy. |
| `opt27` | none | Satisfied by imported evidence (see Done). |
| `full_llama1`, `full_llama3` (gated, optional) | approved access | `full_llama1` complete on Colab L4 (Nov 28); `full_llama3` blocked (capacity/forecast). |

### Pending: agent and human tasks (unchanged, none started)

External matched baseline, native MLA, labeled video QA, independent
reproduction, and human source/submission review (details below) are all still
open. Report them as open; do not mark them complete.

### Pending: reporting and release (none done for the GPU suite yet)

1. Audit every finished job with `research.gpu_audit.audit_job`; commit only jobs
   that pass. Do not commit partial job directories.
2. Run `python -m research.validate_artifacts --require-complete` and
   `python -m research.static_audit` (original studies; inspect their scope).
3. Rebuild the generated report: `python -m research.project_report`, then
   `python -m research.opt_paired --analyze` and `python -m research.report_supplement`.
   `research.project_report` does not yet know about OPT-2.7B, the recovered
   paired evidence or the supplement; link or extend them.
4. Write the final hypothesis-first narrative (section "Build and finish the
   report" below) and update `research/RESULTS_SNAPSHOT.md`,
   `research/RESEARCH_STORY.md` and `research/EXPERIMENTS.md`, which still say
   OPT-2.7B is partial and per-example OPT evidence is missing. Keep RTX 3080 Ti
   and L40S results labeled by hardware; do not pool their timings.
5. On the Brev instance: archive with `research.gpu_archive`, copy the archive
   and `.sha256` back, verify, integrate without overwriting existing evidence,
   push, and only then delete the instance (section "Export, verify, push, then
   delete" below). The local session had no GitHub credentials; push from a
   machine that has them (or `gh auth login` first).

### Next agent: step-by-step

**Inactive fallback: Brev L40S instance**

1. Confirm credits, current price/terms and an operator-approved hour budget;
   provision only the approved instance (see `research/BREV_GPU_PLAN.md`).
2. Clone the branch and run `bash scripts/setup_brev_gpu.sh`; CUDA tests must run,
   not skip. Review `setup-tests.log` and `nvidia-smi`.
3. `bash scripts/run_pending_gpu.sh --groups all` (plan), then run with
   `--max-hours <approved>` inside tmux. Committed `pilot_*` and `full_qwen05`
   outputs are skipped by the audit; `pilot_qwen3`, `full_math15`, etc. run fresh.
   Skip or relabel `opt27` (already satisfied by imported evidence).
4. Audit and commit each completed job; then report, archive, verify, push and
   delete the instance as listed above.

**Active path: the friend's RTX 3080 Ti host (`Fumetsu`)**

1. Fix and verify the GPU cooling first (fan read 0% at 92-93 C under load).
2. Check that nothing is running; `git status` should show only the untracked
   partial `full_math15` outputs.
3. Resume with `scripts/run_gpu_campaign.sh` (adjust `GPU_STOP_AT` so reporting
   time remains before November 20). `qwen3` cannot run here.
4. Audit/commit completed jobs; if the deadline approaches, stop with SIGINT,
   keep partial outputs uncommitted (or clearly labeled partial in the report),
   and move to reporting.

### Local host lessons (RTX 3080 Ti session only; not needed on Brev)

* **Thermal slowdown:** the 3080 Ti ran at 92-93 C with the SM clock pinned at
  600 MHz (`SW Thermal Slowdown: Active`) and `fan.speed` reporting 0%, roughly
  halving throughput (~56-60 s per Math calibration trial vs ~25 s forecast).
  The cooling must be fixed physically. Timings from throttled runs are not
  representative latency measurements.
* **Python:** the default `python3` was 3.14 and `/usr/bin/python3.12` lacked
  `ensurepip`; used `GPU_PYTHON=/home/iec/anaconda3/bin/python3.12 bash scripts/setup_brev_gpu.sh`.
* **Network:** IPv6 was broken and some CDN edges stalled. pip hung on
  `av==19.0.2`; the wheel was downloaded with `curl -4` (PyPI SHA256 verified) and
  installed into `.venv-brev` first. `HF_HUB_DISABLE_XET=1` was needed (the local
  launcher sets it) because the Xet downloader stalled.
* **Resume receipts hash every tracked `*.py`** (true on any host).
* No tmux on this host; the local launcher runs under `nohup setsid`.

## Objective and operating constraints

Finish the executable pending studies on a **Linux CUDA GPU host**, audit the
evidence, and write a hypothesis-first report covering the **entire project**:
the teammate's imported work, completed CPU studies, new GPU studies, failed
controls, negative findings, and genuine remaining dependencies. GPU code being
implemented is not evidence that an experiment has run.

The latest user requested GPU execution for pending experiments. Do not restart
the archival CPU queue. `research.cpu_queue` now requires explicit `--allow-cpu`.
(Original November 9 text below; the status ledger above supersedes its
completion statements.) No GPU instance was provisioned in this session. GPU access, credits and an
operator-approved runtime budget must exist on your host before executing jobs.
Do not change billing, provision extra machines, or spend beyond that budget.

A single L40S 48GB, roughly 64GB+ host RAM and 200GB+ disk is the intended
starting environment. Other NVIDIA CUDA GPUs may work; profile actual capacity
and throughput. Do not promise a speedup from peak specifications. The scripts
require CUDA and do not silently fall back to CPU. Normal preprocessing,
factorization, plotting and report auditing can run on CPU; model experiments
selected by the GPU queue run on CUDA.

## Read the existing evidence before changing experiments

Read these, in order:

1. `research/RESULTS_SNAPSHOT.md` and `research/RESEARCH_STORY.md`.
2. `research/PLAN.md`, `research/AMENDMENTS.md`, `research/METHODS.md`.
3. `research/STATIC_PLAN.md`, `research/CPU_COMPLETION_PLAN.md`,
   `research/CPU_SCORING_AMENDMENT.md`, `research/QWEN_RUNTIME_AMENDMENT.md`.
4. `research/EXPERIMENTS.md`, `research/RELATED_WORK.md`, `research/SELF_REVIEW.md`,
   `research/SKILLS.md` and the actual result manifests referenced there.
5. `configs/research/gpu/suite.json` and all selected GPU configuration files.

Apply scientific-critical-thinking, statistical-analysis, scientific-writing
and peer-review skills if available in your environment; read their SKILL.md
files first. Report which procedures you actually used. The repository records
the previously used skills and their pinned source. If a skill is unavailable,
follow the repository's explicit evidence/protocol checks and say so; do not
claim independent review or human verification from an AI self-audit.

### What already completed

* Imported OPT-1.3B GPU: full 128-document/three-seed calibration and 17 complete
  WT2/PIQA/ARC conditions. Imported/audited, not independently rerun here.
* Local OPT-125M FP32 CPU: **504 reduced-rank calibration trials**, three seeds,
  128 documents/seed, **17 conditions**, full WT2/PIQA/ARC. Do not rerun it merely
  because you now have a GPU. Preserve its distinct precision/runtime provenance.
* Math-1.5B and DeepSeek-distill CPU allocation pilots; four-question reasoning
  probes; Whisper-tiny speech fixture; SmolVLM2 video fixture; allocation ablations.
* Math static deployment: 18 isolated CPU process-memory probes and 292 WT2
  windows/condition; primary 280-window subset excludes pilot-overlapping blocks.
* Math downstream tasks: all 1,838 PIQA and 2,376 ARC examples for native,
  energy50, loss50 seed0 and FP16 cache storage. FP16-storage WT2 also completed.
* Historical base Qwen 0.5B/1.5B/3B pilots are short in-domain tests with a
  BF16-model/FP32-latent accounting caveat. They are not held-out full studies.

Important retained findings: loss allocation often beats energy at 50% bytes,
but loses at other budgets; full OPT-125M calibration still loses in perplexity
at 25%. The additive single-unit surrogate mispredicted joint loss. Static Math
saved only about 0.86% process memory while substantially degrading quality.
FP16 KV storage preserved measured quality closely at half the FP32 KV bytes.
None of that establishes further halving over a native FP16 GPU cache.

The original Qwen0.5B eight-rank CPU run stopped at its deadline guard. A separate
quarter-grid CPU continuation was started and then stopped at the user's GPU
handoff request. Those directories are partial historical evidence. Do not reuse
their partial metrics or wall-clock estimates as new GPU measurements.

## Checkout and setup

```bash
git clone --branch research/kv-compression-reasoning-multimodal \
  https://github.com/iampra/svd-latent-kv-compression-deep-learning.git
cd svd-latent-kv-compression-deep-learning
git fetch origin
git status --short
git rev-parse HEAD
nvidia-smi
bash scripts/setup_brev_gpu.sh
```

Use Python 3.11, 3.12 or 3.13. If `python3` is older, select an already installed
supported interpreter, e.g. `GPU_PYTHON=python3.12 bash scripts/setup_brev_gpu.sh`.
The setup uses official CUDA 12.8 Torch 2.10.0/torchvision 0.25.0 wheels and the
repository's pinned research dependencies. Record any necessary environment
amendment rather than silently upgrading the stack.

CUDA tests must execute on the host, not merely skip. Review
`results/research/gpu/setup-tests.log`, environment-packages.txt and `nvidia-smi`.
Stop on a driver, dependency or correctness failure. Source factors/model/data
caches are intentionally absent from Git and regenerate from pinned sources.
If authenticated HF access is required, use the operator's existing approved
secret mechanism; never print a token, commit .env, or put credentials in logs.

## Plan and run the executable suite

The frozen registry is `configs/research/gpu/suite.json`. Use the launcher from
the repository root:

```bash
# Read-only plan; does not require CUDA or launch model work.
bash scripts/run_pending_gpu.sh --groups all

# Example budget: execute at most 24 wall-clock hours in this invocation.
# Replace 24 with the operator-approved allowance.
bash scripts/run_pending_gpu.sh --run --groups all --max-hours 24
```

Run inside tmux if available so SSH disconnects do not stop the process:

```bash
tmux new -s kv-gpu
bash scripts/run_pending_gpu.sh --run --groups all --max-hours 24
# Detach with Ctrl-b, then d. Reattach: tmux attach -t kv-gpu
```

No flag means **plan only**. `--groups core` is a smaller first batch. Supported
groups: profiles, core, systems, reasoning, activation, multimodal,
text_extended, gated. Dependencies are selected automatically. The default
`all` selection excludes optional gated Llama jobs. Only after confirming approved
model-repository access, add `--include-gated` to a separate invocation.

The queue bounds its process group's runtime, checkpoints work and builds a
partial report even on failure. **That does not stop VM billing.** A stopped
worker is not a deleted VM. Keep the machine only for the approved active work
and evidence transfer. The selected historical $1.06/hour offer had no
stop/start; confirm current provider terms rather than assuming that price.

Status/logs: `results/research/gpu/session/state.json` and `<job-id>.log`.
Rerun the same command/configs to resume after inspecting any failure. Completed
jobs are skipped only after artifact audits. Do not remove queue.lock until you
verify its recorded host/PID has no live worker. Never run two writers against
one output directory. If a budget expires, the current in-flight metric/trial
may rerun; completed checkpoints remain reusable.

### Executable job coverage

| Group | Jobs | Fixed question and required interpretation |
|---|---|---|
| core | Full Qwen2.5-0.5B, Qwen2.5-Math-1.5B, DeepSeek-R1-Distill-Qwen-1.5B | 128 C4 documents/seed, seeds 0/1/2, 1024 tokens, eighth-step rank grid, exact 25/50/75% bytes, all WT2/PIQA/ARC; native/full-rank/uniform/energy/loss plus FP16 storage; 18 conditions/model |
| profiles | Four-document synchronized CUDA timing for the ungated text checkpoints | Numerical gate before forecasting; full and half ranks; warmup; actual GPU/VRAM and allocated/reserved peaks; forecast is not measured end-to-end speedup |
| systems | Static GPU deployment for the three core text models | Four conditions, contexts 128/1024/2048, eight decode steps, three fresh-process repeats = 36 probes/model; static/flexible gate; trimmed factors and discarded original K/V weights; report allocator and cache metadata separately |
| reasoning | Math parent and distill | GSM8K indices 4–103, three sampling seeds, up to 2048 new tokens; native, FP16 storage and declared SVD conditions; strict/flexible extraction and truncation; fixed subset, not official full GSM8K |
| activation | Math parent and distill | Per-seed full calibration second moments; ridge 1e-4; SVD(W L) and right factor Vh L^-1; uniform/weighted-energy allocations at the same budgets; an in-house comparator, not ASVD/Palu reproduction |
| multimodal | Multi-speaker Whisper-tiny and video length control | Pinned LibriSpeech clean validation parquet; three disjoint calibration speaker groups, 12 held-out speakers; video compares short text, repeated text matched in token length, and actual video; teacher preservation is not labeled video-QA accuracy |
| text_extended | Base Qwen2.5-1.5B/3B and OPT-2.7B | Finish held-out loss-aware evidence missing from historical pilots. OPT uses its original FP16 protocol/cap allocator; report rank slack and retained full bases instead of mixing it with exact-byte FP32 Qwen claims |
| gated | Llama-3.2-1B/3B | Pinned existing checkpoints; full protocol only with approved access; no substitute checkpoint or access bypass |

The dataset/model commits are frozen in configs. The larger speech source was
resolved through Hugging Face metadata on November 9 to
`openslr/librispeech_asr@71cacbfb7e2354c4226d01e70d77d5fca3d04ba1`,
`clean/validation/0000.parquet`. The manifest builder checks enough speakers
exist, freezes exact indices and hashes bytes; the evaluator verifies actual
speaker separation. Inspect its manifest before interpreting results.
The speech manifest filters to mono 16kHz inputs of at most 30 seconds and
nonempty transcripts before selection, avoiding silently truncated encoder
inputs with full-transcript targets. Recorded cache sizes are after teacher
transcript prefill, not peak generation memory.

All GPU text comparisons currently use FP32 weights/attention, FP32 SVD latents,
TF32 disabled and eager attention. The half-storage control rounds post-RoPE
K/V to FP16 then dequantizes for FP32 attention. Never call that a saving over
an already-FP16 native cache. If you add a native BF16/FP16 practical study,
freeze a new configuration/output path, numerical controls and matched-byte
comparators. Keep the existing precision-controlled study intact.

## Scientific and operational checks

* Keep every seed/budget outcome, failures and amendments. Do not tune against
  WT2/PIQA/ARC or select the strongest seed after new outcomes. Earlier CPU
  outcomes are already known; these GPU follow-ups are not untouched confirmatory
  preregistrations, and some evaluation data have been inspected before.
* Preserve the frozen numerical limits. Stop and diagnose a failed gate; do not
  simply increase tolerances until it passes. The retained DeepSeek and
  half-storage failures explain why this matters. The independent half-storage
  scorer replaced its failed shared-prefix shortcut; decision agreement alone
  did not establish score equivalence.
* Record actual device, dtype, model/data pins, environment, code commit, factor
  hashes, cache metadata, memory scope, context and scored token/example counts.
  Use fresh processes for memory repeats; synchronization for CUDA timing.
* Keep GPU outputs under `results/research/gpu/` and factors under
  `factors/research/gpu/`. Never mix CPU trial rows into a GPU sweep or use CPU
  completion markers to skip a new GPU experiment. The smaller CPU rank-grid
  amendment is not the GPU rank grid.
* Validate source factor hashes and full-rank/cached/reset controls before
  accepting compressed outcomes. In particular, activation-weighted right factors
  are not orthonormal; full-rank reconstruction and actual inference are checked.
* The text runtime guard requires the forecast plus 50% margin to fit its stated
  calibration allowance. If it fails, preserve evidence and amend a new study;
  do not disable the guard or shrink evaluation/calibration silently.
* Do not pool corpus tokens as independent observations. Paired window/bootstrap
  summaries are conditional descriptions. For multi-sample reasoning, aggregate
  draws by question before uncertainty analysis. Report cap censoring, raw
  outputs and both predeclared extraction rules; no manual favorable grading.
* Repeated text controls prompt length but not semantic content. The video
  fixture still has three evaluation clips and teacher-generated targets.
  Speech uses an explicitly selected multi-speaker subset with simple WER
  normalization; do not relabel it an official full LibriSpeech score.

## Remaining work that requires implementation or external input

The registry's `agent_tasks` are genuine pending tasks, not executable jobs.
Complete them when the allocated resources and time permit; otherwise retain an
explicit blocked/incomplete status and reason in the final report.

1. **Matched external baseline.** Read primary Palu/ASVD/low-bit-cache sources in
   RELATED_WORK.md; select a compatible method and pin its source commit, license,
   environment, checkpoint, calibration and evaluator. Reproduce its actual
   method in an isolated environment if needed; test full-rank/dequantization
   controls and equal total persistent bytes including scales/metadata. Do not
   rename the in-house activation comparator as a published reproduction or copy
   leaderboard numbers into our tables. Freeze its protocol before outcomes.
2. **Native MLA.** R1-Distill-Qwen does not test MLA. Audit a pinned native-MLA
   checkpoint's geometry, dependencies and memory. Implement its shared latent
   cache/positional component explicitly; validate native equivalence, reset and
   byte accounting on a tiny configuration before pretrained sweeps. If the
   available VRAM cannot hold the intended precision/model, record that limit;
   do not quietly quantize weights or assume Qwen's independent K/V adapter fits.
3. **Labeled video QA.** Select a licensed, pinned human-labeled video dataset,
   freeze a diverse subset and actual question/choice scorer, and test native,
   FP16 cache and matched-byte SVD conditions with real video inputs. Preserve
   the VLM-to-decoder bridge and modality/length controls. Report QA accuracy
   separately from teacher KL and include visual-feature/encoder/cache ownership.
4. **Independent reproduction.** An independent person/environment must reproduce
   declared results from pins. An agent rerunning its own code is not independent
   peer review. Record actual verifier identity/time/evidence only when supplied.
5. **Human source and submission review.** Accountable authors must open primary
   sources, verify numerical claims and interpretations and approve submission.
   Never fabricate authorship, reviewer approval, novelty or significance.

For new implementations, add a separate frozen config/extension registry,
numerical tests and artifact audits before outcomes. Use a new queue state
directory if registry/config hashes change. Preserve original CPU and GPU
outputs. Update the pending-task ledger with exact code/evidence paths and
what could not be executed; do not mark everything complete merely to finish.

Each started job records command/config, CUDA runtime and Python source hashes
in execution.json. A partial job refuses to resume after those inputs change.
Use a new output/config and document a protocol amendment for an affected
implementation change; do not silently mix pre-fix and post-fix trial rows.

## Build and finish the report for the entire project

```bash
.venv-brev/bin/python -m research.project_report
# Output: results/research/project-report/REPORT.md
#         results/research/project-report/evidence_index.json
#         results/research/project-report/status.json
```

The generator audits GPU completion, includes existing CPU/imported tables,
static/half-storage findings, and leaves unexecuted dependencies visible. It is
a working report, not an independently reviewed manuscript. The reporting agent
must then write the final connected narrative, starting from the hypothesis:

* What each experiment was intended to distinguish; exact checkpoint, sample,
  precision, controls and memory budget; what actually ran and failed.
* Every native/uniform/energy/loss/storage/activation comparison, every seed and
  budget, uncertainty at the appropriate unit and descriptive scope.
* Whether the narrow hypothesis survived, where its universal version failed,
  whether native quality was preserved, and whether memory/latency improved.
* What supports explanations involving additive-surrogate error, noisy
  calibration, basis choice, GQA geometry, context length or modality; separate
  measured diagnostics from plausible mechanisms and unresolved confounders.
* Perplexity versus task accuracy; reasoning-format/cap effects; speech WER
  versus likelihood; teacher preservation versus human-labeled video ability.
* Actual system tradeoffs, not rank percentages alone; CPU/GPU and dtype
  differences; imported versus reproduced evidence; limits of external baselines.
* Remaining tasks, source verification, evidence provenance and human review.

Create scientific figures with matplotlib from saved data, retain CSV source
tables, and inspect the rendered PNGs. Include native-quality cost versus actual
memory, all-budget allocation curves, seed variability, reasoning accuracy and
truncation, speech/video controls, and calibration time. Do not plot partial
ordered prefixes as final accuracy or call seed ranges confidence intervals.
Existing figures in `results/research/analysis` are pilot/CPU figures and must
keep those labels if reused.

Run `python -m research.validate_artifacts --require-complete` for the original
bounded studies and `python -m research.static_audit` for the original static
follow-up; inspect their scope rather than treating them as GPU validators.
Use `research.gpu_audit.audit_job` for each new job. A completion JSON alone is
insufficient. Missing historical ignored factor/per-example files are provenance
limitations, not permission to invent data or silently claim reproduction.

## Export, verify, push, then delete the compute instance

After all workers exit (or a documented budget/failure stop), build the report:

```bash
.venv-brev/bin/python -m research.project_report
.venv-brev/bin/python -m research.gpu_archive \
  --output /home/ubuntu/workspace/kv-gpu-results.tar.gz
```

The archive includes tracked project source/evidence plus new GPU outputs and
factor tensors, an internal SHA256 manifest and an external archive checksum.
It excludes credentials and downloaded model/data caches. It verifies every
archive member before declaring export success. If a custom state directory
was used, independently confirm its workers are stopped as well.

Copy the archive **and its .sha256 file** back to durable local storage using
the actual instance SSH details. On the user's Windows repository, verify:

```powershell
.\.venv\Scripts\python.exe -m research.gpu_archive --verify .\artifacts\kv-gpu-results.tar.gz
Get-FileHash .\artifacts\kv-gpu-results.tar.gz -Algorithm SHA256
```

Compare that archive hash with the remote .sha256 file. Extract into a separate
review directory, then integrate new GPU results/factors without overwriting
historical CPU evidence. Keep source factors locally even though Git ignores
them. Commit/push small reports, manifests, outputs, logs and figures on the
research branch; do not push secrets, raw model weights or large source caches.
Record the final remote commit and verify the push succeeded.

Only after the local archive verifies and required evidence is durable should
the allocated experiment instance be deleted, as requested by the user. Verify
its identity first. Do not delete an unrelated instance or let a failed export
be mistaken for a successful backup. Report what completed, what remains, exact
artifact locations, resource use and whether deletion actually succeeded.
