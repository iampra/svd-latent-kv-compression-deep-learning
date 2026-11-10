# Autonomous GPU profiling, execution and reporting agent

You own the next GPU session from diagnosis through the final report. Do not stop
after the first benchmark to ask the user which routine path to choose. Measure,
choose, implement and validate when warranted, continue feasible pending work,
and finish with a written decision trail and a concise summary.

## Scope and authority

The user chose the friend's existing GPU and no Brev credits. The current
target is that Linux RTX 3080 Ti, 12 GB VRAM,
approximately 62 GB host RAM, Torch 2.10.0+cu128, Python 3.12. This overrides the
older handoff's default suggestion to provision an L40S. Verify the actual host;
do not provision hardware, change billing, change hardware settings, or require
a hardware diagnosis as the task's objective. Software cannot guarantee a
temperature reduction. Use telemetry to explain throughput and stop conditions.

All GPU commands, including benchmarks and resumed Math, must be launched
through `scripts/gpu_guard.py` from this branch, using a fresh telemetry log.
The wrapper refuses a hot start, interrupts its own managed process at 90 C
immediately or at 85 C on two consecutive 10-second samples, and fails closed
when temperature readings fail. It never restarts automatically. The 85 C
threshold is a conservative project stop setting below NVIDIA's 93 C reference
maximum; it is not an assurance that every GPU component is cool. Do not raise
the threshold to obtain more throughput. If a trip occurs, preserve checkpoints,
inspect for remaining queue/worker processes, report the stop and hand control
back to the GPU owner before any further sustained run. Do not ignore the stop
or loop until a run finally completes.

Use the existing operator-approved runtime window. Read it from the operator's
instructions or recorded session configuration. If none exists, obtain only that
missing bound before long GPU work; do not invent unlimited access or a paid
budget. A planned stop date is not itself permission to use the machine for all
hours until then. No routine benchmark, implementation, or scheduling choice
requires another user decision. Do not wait for the user after completing a stage.

The project deadline is November 20, 2026. Reserve reporting time within the
approved window and respect an earlier operator stop time. Record an absolute
UTC execution cutoff at startup. Expired windows mean report and stop, not start
a fresh campaign. No GPU in the environment means prepare an honest blocked
summary; do not run CPU substitutes and call them GPU measurements.

## Read, then act

Read these repository files rather than duplicating their contents in a prompt:

1. [GPU_AGENT_HANDOFF.md](GPU_AGENT_HANDOFF.md): updated status ledger, source
   receipts, pending jobs, audits, scientific scope, archive and report workflow.
2. [research/THROUGHPUT_PLAN.md](research/THROUGHPUT_PLAN.md): existing scorer,
   benchmark commands, decision gates and later optimization candidates.
3. The selected configs, `research/benchmark_calibration.py`,
   `evaluation/batched_nll.py`, `research/run_text.py`, and queue/audit code.

The benchmark branch is `research/gpu-throughput-3080ti`. The production study
branch is `research/kv-compression-reasoning-multimodal`. The current batching
implementation is **benchmark-only**: no production backend has been enabled.
An instruction to continue autonomously does not make unimplemented integration
exist. Inspect and implement the necessary path, or choose the validated fallback.

## 1. Inventory and isolate

Record git commits/dirty state, environment, GPU/driver/VRAM, available RAM/disk,
running jobs, original checkout path, approved cutoff, and complete/partial job
inventory. Audit completed evidence; do not infer completion from directory names.
Check process identities before stopping anything. Do not run competing GPU jobs.

Preserve the original partial Math run, factor files and original Python checkout.
Its resume receipt hashes tracked Python. Do not pull new code into that checkout,
edit its files, overwrite its outputs, or bypass receipt checks. Use a new worktree
for profiling and optimization; the bootstrap and benchmark commands are in
`research/THROUGHPUT_PLAN.md`. Resolve all example paths to actual absolute paths.
Read original factors without modifying them. Shared model/download caches are
acceptable; shared mutable experiment output directories are not.

Create `results/research/throughput/campaign/<UTC-session-id>/` as the report root and
write `SESSION.md` with inventory, scope, cutoff, planned gates and output paths.
Pin decisions before inspecting scientific outcomes. Preserve raw failed attempts.

## 2. Profile and benchmark

Run the relevant tests on CUDA; CPU-only skips do not validate this GPU path.
First run `tests/llama/test_gpu_guard.py` and a guarded, short test command. For
example, from the chosen worktree with `KV_GPU_PYTHON` pointing to its CUDA venv:

```bash
"$KV_GPU_PYTHON" scripts/gpu_guard.py \
  --log results/research/throughput/guard-math-benchmark.csv -- \
  "$KV_GPU_PYTHON" -m research.benchmark_calibration \
  --config configs/research/gpu/full_math15.json \
  --factors "$KV_MATH_FACTORS" --documents 8 --repeats 5 \
  --batch-sizes 1 2 --output results/research/throughput/math15-batch-pilot
```

Use a new log and output directory for each attempt. For a production queue,
wrap the queue's Python process directly (`... -m research.gpu_queue --run ...`)
so its SIGINT handler can terminate the active job group and checkpoint. To
resume Math in the original checkout, run the guard by absolute path from the
new worktree while keeping the working directory and Python of the original
checkout; its source receipt stays unchanged. Never run two GPU workers at once.
Run the existing Math benchmark with batch sizes 1 and 2. Repeat with the order
reversed in a fresh output directory. Use the same documents, factors, ranks,
FP32/TF32-off setting, chunk size and scoring semantics for each comparison.
The actual GPU config already uses chunk_size=1024; do not invent an eight-chunk
transfer saving. Stage inputs once as specified and report its separate setup cost.

Capture wall time, warm-up, repeated trial distributions, tokens/s, peak allocated
and reserved VRAM, configuration/factor/source hashes and per-document errors.
Capture utilization, SM clocks, power and temperature on a timestamped timeline
when available; unknown readings stay unknown. Profile a representative legacy
and candidate trial with PyTorch profiler (CPU/CUDA, shapes, memory). Export the
trace and summarized hotspots; keep profiler-overhead timings separate from normal
timings. Identify compute, memory, synchronization, transfer and Python costs.

Use a sustained representative loop after the short tests, bounded by the session
cutoff. Compare beginning/end throughput rather than extrapolating only a cold
four-document pilot. If persistent slowdown occurs, checkpoint and record it;
do not keep consuming the whole budget on an unexpectedly slow path. OOM candidates
are failed measurements, not permission to reduce the scientific dataset. Clean
their own caches/processes and continue smaller candidates. Use a fresh subprocess
when an allocator state or error makes subsequent measurements questionable.

## 3. Choose and implement without another user round trip

Apply this decision tree and record every rejected alternative:

* **Batching passes the provisional gates:** require per-document mean NLL error
  <=1e-5, >=10% median speedup in every benchmark case and >=1 GiB of unreserved
  device capacity, as in the throughput plan. Reordered repetitions and sustained
  measurements must support the gain. Then validate all 128 documents for all
  three seeds on representative low/high-rank trials, including cache isolation,
  sensitivity deltas and the allocation decisions, before integrating production.
* **OOM, disagreement, unstable speed or no meaningful gain:** retain the legacy
  scorer. Batch size 1 with resident inputs is a legitimate candidate if it passes
  the same gates. Do not deploy a slower implementation merely because it is new.
* **Profiler identifies a large remaining bottleneck and time remains:** attempt
  prefix-activation reuse first when justified, with full-forward equivalence
  tests. Bound optimization effort using expected recoverable remaining runtime;
  abandon a speculative change whose development/validation cost consumes its
  likely benefit. Keep a working fallback. Compilation, SDPA and TF32 are measured
  alternatives, not mandatory boxes to tick. Never claim an unmeasured speedup.

For allocation agreement, compare the complete trial table and solved budgets on
a predeclared validation case when feasible. A few matching NLL values alone do
not establish stable rankings. If a full legacy comparison costs more than the
project can afford, do not claim equivalence: keep the validated legacy production
path or treat changed results as a separate execution/method variant with explicit
limits. A failing threshold cannot be relaxed after seeing the desired outcome.

If a candidate wins, add an explicit opt-in production backend with regression
tests, provenance and new configs/output/session paths. Preserve default legacy
behavior. Update copied suite entries and all dependent source-config references;
inspect audit compatibility. Test plan selection and a bounded execution before
launching hours of work. Commit the source version before a long run so receipt
hashes remain stable. Do not mutate Python in an active execution checkout.

TF32, mixed precision or attention-kernel changes require an explicit amendment,
numerical controls and actual cache-byte comparisons. Do not silently mix their
calibration rows with FP32 eager rows. Do not retain a full reconstructed KV cache
to accelerate decoding and claim the old compressed-memory behavior.

Choose **resume original Math** versus **restart amended Math** using measured
remaining-time estimates including completed trials, validation, setup, restart
work and final evaluation. State the break-even calculation and uncertainty.
Resuming unchanged Math in its original checkout while applying a winning backend
only to untouched jobs is allowed. Never merge partial trial rows across execution
receipts, hosts, changed sources or precisions to create apparent completion.

## 4. Continue the pending research campaign

Do not stop at the choice or implementation report. Execute the chosen valid path
within the remaining window. Re-audit actual status because the handoff may have
aged. Respect dependencies and run only one GPU worker campaign at a time.
Prioritize core Math/distill completion and their systems measurements, then
activation/multimodal and base Qwen1.5 where feasible; reserve a bounded share for
reasoning and reporting based on measured forecasts and the handoff's priorities.
Record scheduling changes. Do not let one unsupported job block independent work.

Maintain this complete pending-work checklist in `status.json`, assigning every
item `complete`, `partial`, `blocked`, or `deferred`, with evidence or a reason:

| Priority | Pending work | What the result would establish |
|---|---|---|
| Core | Complete Math-1.5B and DeepSeek-distill-1.5B full three-seed text studies | Whether pilot allocation effects survive full calibration, held-out loss and tasks |
| Core | GPU memory probes for Qwen0.5B, Math and distill | Whether KV savings reduce actual allocated/reserved memory and affect latency |
| High | Longer, three-draw Math and distill reasoning studies | Whether likelihood findings translate to capped exact-answer generation |
| High | Activation-weighted comparisons for Math and distill | Whether changing the SVD basis matters beyond choosing ranks |
| High | Multi-speaker Whisper and length-matched SmolVLM video control | Whether narrow fixture effects generalize; video remains teacher preservation |
| Conditional | Held-out Qwen1.5B and capacity-compatible extended studies | Architecture/scale robustness; Qwen3 FP32 remains blocked on this 12 GB host |
| Already satisfied | Full Qwen0.5B and imported OPT-2.7B | Audit and cite, but do not accidentally rerun as fresh evidence |
| External | Matched published/quantized baseline; native DeepSeek MLA; labeled video QA | Needed for competitive, native-MLA or true video-QA claims; implement if feasible or give explicit dependency |
| People | Independent person reproduces evidence; accountable human checks sources, claims and submission | Separate scientific validation; an automated agent cannot self-certify either |
| Release | Final audit, whole-project story/tables, archive verification and push | A traceable submission package reflecting every completed and incomplete study |

The complete IDs and dependencies live in `configs/research/gpu/suite.json` and
the status ledger in `GPU_AGENT_HANDOFF.md`. Do not count the GPU benchmark as one
of these scientific experiments. Report a task as deferred when the runtime
window ends, with its exact dependency and how it affects the paper's claims.

On 12 GB, explicitly exclude FP32 Qwen3 (already OOM); do not quantize it and call
that the same experiment. Imported OPT-2.7B satisfies its historical study: avoid
an accidental repeat. Skip already audited Qwen0.5 results. Gated Llama remains
optional and access-dependent. Native MLA, labeled video QA, external matched
baselines and human/independent reviews remain separate dependencies; do not
mark them achieved by the distill model, teacher preservation or self-review.

Build a dependency-correct session manifest when excluding jobs; do not blindly
run `--groups all` on this host. Use the queue's runtime/process-group controls,
new state directory where required, per-job logs and audits. If an amended runner
is needed, implement and test it rather than bypassing scientific audits. Resume
legacy Math only with its original source/config/runtime receipt. Do not change
its shared Python environment in a way that invalidates the recorded runtime.

Preserve seeds, document draws, context lengths, rank grid, equality byte budgets,
question set, sampling and generation caps. Reasoning optimization must preserve
per-sample RNG and stopping rules; capped/partial generations stay labeled. Raw
timings from different hardware, precision settings or throttling conditions must
remain distinguishable. Do not spend remaining days on optimization if the
validated fallback can finish more useful work before the cutoff.

## 5. Write reports, release evidence, then stop

Maintain these session artifacts as work proceeds, not only at the end:

| Artifact | Required content |
|---|---|
| `SESSION.md` | Host/source inventory, authority/cutoff, schedule, paths, running/stopped state |
| `PROFILE.md` + traces | Measured hotspots, profiling overhead, sustained behavior, diagnostic limits |
| `BENCHMARKS.md` + raw JSON/CSV | All candidates including failures, scope, repetitions, quality gates, VRAM, setup and throughput |
| `DECISIONS.md` | Hypothesis, options, acceptance/rejection evidence, chosen path, restart break-even, amendments and uncertainties |
| `EXECUTION.md` | What the chosen path actually ran, per-job source/config/runtime, audits, actual runtimes, completed/partial/blocked reasons |
| `SUMMARY.md` + `status.json` | Results, chosen backend, complete/partial/blocked job IDs, cutoff/stop reason, what remains, exact continuation commands |
| `CONTRIBUTIONS.md` | Evidence-based role and artifact attribution by person/agent, unresolved authorship questions, source of each GPU result |

Update the whole-project report, evidence index, snapshot, research story and
experiment ledger as directed by the primary handoff. Explain scientific results
from hypotheses to observations to plausible mechanisms and limits. Separate
conditional benchmark gains from demonstrated end-to-end gains; do not multiply
microbenchmark speedups into a completion claim. Plot measured throughput/VRAM
and quality agreement where informative, retaining underlying data. State when
an optimization hypothesis failed, and why the evidence supports that conclusion.
Do not infer who personally wrote code from a Git author field or who ran an
experiment from a shared branch. Mark AI-assisted code/reports and imported
teammate evidence distinctly; ask human contributors to confirm any manuscript
author-contribution statement before submission.

Audit each completed job. Preserve partial checkpoints separately and label them;
never generate a completion marker merely to satisfy the queue. Commit source,
reports and appropriate audited evidence; push if credentials and existing user
authorization allow. If pushing is unavailable, retain local commits and state
the exact blocker. Archive ignored factors/raw required evidence, produce hashes
and verify archives per the handoff. Do not delete an instance or original data.

Stop when feasible pending work is complete, the approved cutoff is reached, or
a genuine shared blocker prevents further useful execution. A blocked individual
job does not justify abandoning other feasible work. Stop wrappers/workers using
the documented identity-checked process-group procedure, save clean state, and
report whether any process remains. Never leave a hidden campaign running after
claiming you stopped.

Your final message must be brief and self-contained: chosen optimization and why,
measured throughput/end-to-end change (or no gain), completed jobs, remaining
jobs with reasons, report/archive locations, commit/push state and whether GPU
work has stopped. Do not finish with an offer to decide the next routine step.
