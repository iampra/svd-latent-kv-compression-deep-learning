# Decisions

Decisions were fixed against the pre-registered gates in
`research/THROUGHPUT_PLAN.md`; no threshold was changed after seeing results.

## D1. Calibration batching: rejected; keep the legacy scorer

* Hypothesis: batching independent documents improves weight reuse and throughput.
* Evidence: in the completed `full` case, resident batch 1 and batch 2 run at 0.989x
  and 0.988x the legacy scorer, with ~5,160 tokens/s for all. The GPU already sits
  at 99-100% utilization and ~395 W with batch 1, consistent with a compute-bound
  FP32 forward where larger batches add no throughput.
* The gate needs >=10% speedup in **every** case. Failing one case already rejects
  both candidates, so the three unmeasured cases cannot change the decision.
  Batch 2 also fails the 1 GiB capacity gate (0.70 GiB free).
* Uncertainty: one case, 5 repeats, rising temperature and no reversed-order repeat.
  The sub-2% gaps should not be read as batching being slower; they show no gain.
* Rejected alternatives: batch 2 (no gain, VRAM); resident batch 1 (no gain);
  "deploy anyway because new" (prohibited).

## D2. Further optimisation (profiling, prefix reuse, TF32/SDPA): not attempted

Blocked by the guard stop before profiling. Prefix-activation reuse remains the
plan's next candidate, but without a profile its recoverable share is unknown.
TF32/SDPA would be precision/kernel amendments needing new configs and controls.

## D3. Resume original Math vs restart amended Math: resume (when allowed)

No backend changed, so a restart gains no speed and discards completed work.
Break-even: restarting loses 412 seed-0 trials, ~2.9 h at the unthrottled pilot rate
(~25 s/trial) or ~6.4 h at the November 10 throttled rate (~56 s/trial), plus factor
and baseline-evaluation setup, for zero speedup. Remaining Math after resume:
764 trials + 9 loss-aware evaluations, ~6-7 h unthrottled (rough; the November 10
partial run was thermally throttled). Resume in the original checkout with its
own Python and receipt, wrapped by the guard from this worktree.

## D4. No sustained GPU work after the guard trip

The guard stopped the first managed process at 89 C. The brief requires preserving
checkpoints, verifying no processes remain, and returning control to the GPU owner.
No retry, threshold change or loop was attempted.

## D5. Llama: blocked; 1B first when unblocked, 3B expected to fail capacity

No Hugging Face token is readable on this host (401 on the pinned config). When
access works: run `full_llama1` first (~1.24B params, ~5 GB FP32 weights by the
model card, not verified on host). Do not attempt FP32 Llama-3.2-3B on 12 GB:
~3.21B params is ~12.8 GB of weights before activations, above the 11.64 GiB
usable, the same capacity failure as Qwen2.5-3B. Do not quantize or substitute.

## D6. Reporting

Committed audits from the original Windows host (`require_factors=true`) were kept.
This host's weaker saved-outcome audits (factors absent here) are stored in the
session folder only, so stronger evidence is not overwritten.
