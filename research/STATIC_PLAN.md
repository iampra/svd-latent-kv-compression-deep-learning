# Static deployment follow-up: fixed before new pretrained outcomes

This exploratory systems follow-up uses the existing research branch and the
pinned Qwen2.5-Math-1.5B checkpoint. Previous pilot outcomes are known. It asks
whether storing only selected factors and omitting original K/V weights reduces
actual CPU process memory while preserving the corresponding compressed model.
It does not claim that compression preserves native quality.

Freeze the existing `loss_b50_seed0` and `energy_b50` allocations. Seed 0 is the
canonical illustrative seed and was also the strongest observed pilot seed;
selection is therefore post hoc and cannot support a seed-robust claim. No new
allocation is tuned using the expanded evaluation.

Export one shared FP32 trunk plus small condition-specific projection files.
Native and static models load the same trunk using mmap and a meta scaffold.
Static files contain actual prefix tensors, without full-basis backing storage
or original K/V projection weights. Tests must cover cached/whole stepping,
reset, storage release, and export/load round trips. Pretrained native/full-rank
and flexible/static checks use max-absolute logit error <=5e-4, relative L2 <=1e-5,
and predictive mean-NLL error <=1e-4. Failures stop the relevant comparisons.

Memory: fresh sequential subprocesses, FP32 eager attention, 6 Torch threads,
native / flexible loss50 / static loss50, contexts 128 and 1024, three repetitions.
Use the same fixed token prefixes, prefill plus eight greedy decode steps and
`logits_to_keep=1`. Report sampled inference-phase RSS/private commit and OS
lifetime peak working set/private commit. The external sampler targets 10 ms;
sampling can miss peaks. File-backed mmap pages contribute to working set, but
not all to private commit; report both. No cache flushing or working-set trimming.
Process memory and tensor payload are distinct outcomes. No GPU extrapolation.

Quality: native, static energy50, static loss50 seed0 on **every** complete
1024-token WikiText-2 test window, full-prefill chunk 1024. Save each window and
checkpoint for resumption. Primary expanded subset excludes every 1024-token
window overlapping any previously inspected 128-token pilot window; report the
full test set as a secondary, partially inspected analysis. Tokenize once with
the pinned tokenizer; retain indices/hash and excluded spans. Paired window
contrasts remain descriptive. Calibration remains the original one-document
pilot: this does not complete the 128-document calibration protocol or PIQA/ARC.

Run conditions sequentially on CPU. Preserve original studies and failures.
Human verification and independent reproduction remain pending. Report all
memory repetitions and all quality outcomes, including no benefit or regressions.

Execution notes: the dataset fingerprint was recorded by deterministic
recomputation after the first quality worker started; the loader verifies the
pinned raw-text hash each time it tokenizes. Tokenization is repeated per worker,
not globally shared. A supplementary 1024-token cached target-likelihood parity
check was added after memory measurement, before compressed full-corpus outcomes,
using excluded window 0. Its limits were fixed before inspection: maximum
target-logprob error 5e-4 and mean-NLL error 1e-4. No allocations or primary
sample-selection rules changed.
