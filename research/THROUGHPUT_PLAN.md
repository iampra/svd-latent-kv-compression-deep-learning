# RTX 3080 Ti: measure before changing pending experiments

For the autonomous agent's full decision-and-execution workflow, start at
`GPU_OPTIMIZATION_AGENT.md`. This document specifies the initial benchmark only.

November 10, 2026. This is a benchmark-only extension. The frozen GPU suite,
legacy scorer, pending-job outputs, arithmetic settings and scientific protocol
are unchanged. No speedup has been established on the local CPU-only machine.

Local validation: 27 tests passed, 1 CUDA-only test skipped, using
`tests/evaluation/test_batched_nll.py` and `tests/evaluation/test_evaluation.py`.
This covers native/latent Qwen2 and Llama, independent documents, non-divisible
final batches, several chunk sizes, invalid inputs and exception cleanup.
The benchmark CLI help was checked; no pretrained GPU experiment ran locally.

## First experiment: batch independent calibration documents

`evaluation/batched_nll.py` scores equal-length independent documents in batches,
stages token IDs on the execution device, retains token log probabilities until
float64 per-document summation, and transfers only the final document totals.
It uses the existing cache adapter and clears history between batches and on
exceptions. There is no padding or document concatenation.

The original Math configuration already uses chunk_size=1024. This change does
not claim to remove eight chunk transfers from that run. Its main hypothesis is
that batching improves weight reuse and throughput within 12 GB of VRAM.

## Run on the friend's GPU host in a separate worktree

Preserve the original partial Math run and its pinned checkout. Do not pull these
changes into that working tree: resume receipts hash tracked Python files.
The benchmark only reads the original factor files; it does not resume, edit,
or replace the partial job. Stop other GPU jobs before benchmarking.

```bash
git fetch origin
git worktree add ../kv-throughput origin/research/gpu-throughput-3080ti
cd ../kv-throughput
# Set these to absolute paths in the ORIGINAL checkout, before running:
export KV_GPU_PYTHON=/absolute/path/to/original/.venv-brev/bin/python
export KV_MATH_FACTORS=/absolute/path/to/original/factors/research/gpu/full_math15
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export HF_HUB_DISABLE_XET=1  # original host needed this network workaround

"$KV_GPU_PYTHON" -m pytest -q tests/evaluation/test_batched_nll.py tests/llama/test_gpu_guard.py
"$KV_GPU_PYTHON" scripts/gpu_guard.py \
  --log results/research/throughput/guard-math-batch-pilot.csv -- \
  "$KV_GPU_PYTHON" -m research.benchmark_calibration \
  --config configs/research/gpu/full_math15.json \
  --factors "$KV_MATH_FACTORS" \
  --documents 8 --repeats 5 --batch-sizes 1 2 \
  --output results/research/throughput/math15-batch-pilot
```

The temperature guard checks before launch, samples every 10 seconds, and stops
its own job at 90 C immediately or after two readings at/above 85 C. A failed
temperature query also stops it. It does not auto-restart. If it trips, inspect
queue and worker PIDs and report the stop; do not keep trying the same long run.
This is a conservative software stop and does not measure every GPU component.

The benchmark uses existing pinned data manifests and model revisions. Run from
the new worktree; cached HF downloads can be reused. It requires CUDA and the
original SVD files; it does not silently regenerate them. It refuses to overwrite
the chosen output directory. Missing data caches may require downloads. Setup,
factor loading and verification time are additional to the timed scorer calls.

## Decision rule

Read `benchmark.json` and retain failed gates/OOM cases. Four configurations cover
full rank, uniform half rank, and minimum-rank perturbations in the first and
last units. Each candidate receives an untimed warm-up and repeated timed passes.
Peak allocated/reserved VRAM, raw timing samples and per-document mean losses are
recorded. Legacy timing includes its normal input transfers; optimized timing
amortizes staging outside scoring, matching repeated calibration-trial use.

A *provisional* candidate must pass absolute per-document mean NLL error <=1e-5,
show >=10% median speedup in every case and leave >=1 GiB outside peak reserved
capacity. This capacity check is not a guarantee against future OOM or other GPU
processes. Candidate order can affect clocks/cache state; repeat with a fresh
output directory and `--batch-sizes 2 1` before treating small differences as
reliable. The CLI preserves the requested candidate order.

Before production adoption, compare all 128 documents for all three seeds on
representative low/high-rank trials, sensitivity deltas, and selected allocations.
The pilot alone does not establish allocation equivalence. Measure a sustained
run and include setup/validation time in the restart decision.

If no candidate qualifies, keep the original scorer. If it qualifies, integrate
as an explicit opt-in backend with new configs, output paths and queue receipts.
Never merge new and old partial sensitivity rows by silently bypassing receipts.
Decide whether restarting partial Math is worth its lost progress; other pending
jobs can use an approved new backend without discarding that work.

## Subsequent stages, only after this benchmark

1. Reuse hidden states entering the perturbed layer across K/V rank trials.
   Recompute that layer and all downstream layers; compare against full forwards.
   Account for staging and output-head time rather than promising a 2x speedup.
2. Test TF32 as a separate precision amendment, including allocation stability;
   then consider SDPA with explicit cached-position masking and equivalence tests.
3. Optimize reasoning independently: batch requests with per-sample RNG and
   preserve exact stopping/scoring semantics. Do not retain a full reconstructed
   KV cache and then claim the original compressed-memory behavior.
4. Add sustained-throughput monitoring and checkpointed early exit on persistent
   slowdown. Throughput optimizations do not guarantee lower temperature.

Do not reduce seeds, calibration documents, contexts, rank grid or generation
caps as an undocumented speed optimization. Do not launch Qwen3 FP32 on 12 GB.
Keep imported OPT-2.7B marked satisfied in planning rather than rerunning it by
accident. Finish reporting from completed evidence even when extensions remain.
