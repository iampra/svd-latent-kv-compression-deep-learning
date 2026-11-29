# Results available on November 9, 2026

> **Status note, November 29, 2026:** this document is a historical snapshot. The current
> results, including the complete Llama-3.2-1B study (Colab L4) and the closed status of
> every unfinished study, are in
> [WHOLE_PROJECT_REPORT.md](../results/research/project-report/WHOLE_PROJECT_REPORT.md) and
> [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md).

Working research explanation. Numerical claims below refer to retained local
artifacts, not independent reproduction or human-verified publication claims.
The CPU continuation is in progress. Do not interpret queued studies as results.

November 9 update: OPT-125M completed its full study. The original Qwen0.5B
eight-rank run stopped at the deadline guard. A separate quarter-step revision
is being started with a fresh timing check; see QWEN_RUNTIME_AMENDMENT.md.

## Starting hypothesis

At a fixed number of KV-cache bytes, choose per-layer K/V ranks using the loss
caused by isolated compression, rather than equal ranks or weight energy.
Calibration loss observes a projection's effect on actual inputs; spectral
energy alone need not measure predictive importance. The basis remains ordinary
weight SVD: these experiments change rank allocation, not the basis-learning rule.

Three questions must be kept separate: Does loss allocation beat energy? Does
it preserve the original model? Does it save actual process memory or runtime?

## Models and evidence

| Model | Work actually completed | Evidence strength |
|---|---|---|
| OPT-1.3B | Teammate's full GPU study: three seeds, 128 C4 documents each, 1024-token calibration, full WT2/PIQA/ARC | Imported and audited; not independently rerun here |
| Qwen2.5-Math-1.5B | Three-seed CPU pilot, reasoning probe, allocation ablations, static deployment, full WT2 and 18 memory probes | Expanded evaluation, but static allocations still use one-document calibration |
| DeepSeek-R1-Distill-Qwen-1.5B | Three-seed CPU pilot and bounded reasoning probe | Small sample; Qwen attention, not native DeepSeek MLA |
| Whisper-tiny | 17 speech conditions, eight evaluation recordings | One narrow speech fixture; not an official LibriSpeech benchmark score |
| SmolVLM2-500M-Video-Instruct | Three held-out fixture clips, six conditions, teacher-preservation measures | Not labeled video-QA accuracy; two frames per clip |
| Qwen2.5 base 0.5B/1.5B/3B | Historical uniform/energy pilots and dtype audit | Short in-domain repeated text, not held-out loss-aware benchmarks |

Meta Llama has no pretrained result because repository access is gated. OPT-2.7B
has verification/partial sensitivity, not a completed quality benchmark.
The full OPT-125M CPU study is complete; the Qwen2.5-0.5B continuation has not
produced compressed outcomes.

## Reading the metrics

NLL is average negative log probability of the next correct token; lower is
better. Perplexity is exp(NLL), also lower is better, and is not accuracy.
PIQA/ARC accuracy is the fraction of correct multiple-choice selections; higher
is better. WER measures word substitutions, deletions and insertions relative to
reference words; lower is better. Teacher KL measures distribution drift from
the original model, not agreement with ground truth; lower is better.

Compare methods within a model and protocol. Raw NLL or perplexity across
different models, tokenizers and context lengths does not rank overall ability.
Percent KV retained is not percent total RAM retained.

## Most informative new result: Math-1.5B quality versus memory

All 292 complete WT2 windows were evaluated per condition at 1024 tokens. The
primary subset excludes 12 blocks overlapping inspected pilot data: 280 windows,
286,440 scored targets per condition. Loss seed0 was selected after the pilot
and was its strongest seed; this is not a seed-robust expanded result.

| Condition | Primary perplexity | Interpretation |
|---|---:|---|
| Native | 20.5849 | Original model |
| Energy allocation, 50% KV | 15,744.0458 | Severe quality damage |
| Loss allocation seed0, 50% KV | 53.6912 | Better than energy, still 2.61 times native perplexity |

In separate controlled prefill/decode probes, median sampled peak working set
fell from 6,683.74 to 6,626.55 MiB: 57.19 MiB or 0.86%, over three isolated
technical repeats. Quality and memory use different workloads. No speedup or GPU
memory saving has been demonstrated by this comparison. Native weights dominate
memory and GQA already makes the cache comparatively small.

![Quality and actual memory](../results/research/analysis/static_quality_memory.png)

This is a useful allocation result and a poor current deployment tradeoff.
Source: [static report](../results/research/static-deployment/REPORT.md).

## Was the allocation hypothesis correct?

In the CPU pilots, calibration uses one 128-token C4 document per seed, and
evaluation uses twelve 128-token WT2 windows. Values are NLL, not perplexity.

| Model | Native | Energy at 50% KV | Loss at 50%, three-seed range |
|---|---:|---:|---:|
| Math-1.5B | 3.77392 | 9.26181 | 4.50977 to 5.08846 |
| DeepSeek distill | 4.49925 | 8.91205 | 5.61484 to 5.95229 |

Loss allocation wins all six seed comparisons against energy at the primary
50% budget, while all compressed conditions remain worse than native. At 75%,
energy beats all three Math loss allocations; DeepSeek loss wins two seeds and
loses one. At 25%, every unit is at the minimum allowed rank and allocations are
identical by construction. That endpoint does not compare allocation decisions.

![Every budget retained](../results/research/analysis/allocation_quality.png)

Plot error bars show three-seed ranges, not confidence intervals. Panels use
different protocols/scales and must not be pooled. Source:
[all outcome tables](../results/research/analysis/TABLES.md).

## Full benchmark-scale evidence already supplied by the team

OPT-1.3B uses full 128-document calibration per seed, three seeds, 280 WT2
windows, 1,838 PIQA examples and 2,376 ARC-Easy examples. These are imported GPU
results; summary audits do not constitute an independent rerun.

| Condition | Perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|
| Native | 16.8031 | 71.00% | 56.78% |
| Uniform, 50% KV | 18.1139 | 69.59% | 53.32% |
| Energy, 50% KV | 17.6674 | 69.64% | 54.04% |
| Loss, 50% KV, three-seed range | 17.3684 to 17.3898 | 71.16% to 71.55% | 55.68% to 56.06% |

Loss beats energy on all three reported measures at this budget. It still has
worse perplexity and ARC accuracy than native. Small PIQA gains do not show
general ability improvement; retained summaries lack per-example paired evidence.
The old implementation also raises its recorded CUDA allocation peak by about
23.5% despite halving KV payload, because it retains full prepared factors.
Source: [imported metrics](../results/research/analysis/imported_opt_metrics.csv)
and [memory audit](../results/research/analysis/imported_opt_memory_audit.csv).

## Why the allocation can help and still fail

The optimizer sums single-unit damage estimates. Actual joint compression does
not obey that additive assumption. On Math calibration at 50%, it predicted an
NLL improvement of about 0.27 to 0.33; measured joint NLL instead worsened by
about 0.46 to 0.66. The prediction even had the wrong sign on its own calibration
sample. DeepSeek shows the same wrong-sign pattern. Attention nonlinearities and
interacting residual streams are plausible mechanisms, not experimentally
isolated causes here. More calibration may reduce noise but cannot guarantee
additivity. Zero-clipping negative estimates and imposing a 50% minimum unit rank
did not fix the Math 75% reversal across all seeds.

## Speech, video and reasoning

Whisper-tiny native WER is 12.42% (20 errors over 161 reference words). Uniform
and energy at 50% self-KV give 13.04% (21 errors); loss seeds give 13.04%, 13.04%
and 10.56% (17 errors). Loss improves transcript NLL over energy in all three
seeds but does not consistently improve transcription. Half the targeted self-KV
saves only about 1.54% of aggregate self-plus-cross KV because untouched
cross-attention dominates. At 25%, WER rises to 86.34%.

SmolVLM2 at 50% decoder KV gives mean teacher KL 6.1243 for energy, 1.7404 for
text-calibrated loss and 1.3200 for video-calibrated loss. Video calibration
preserves native behavior better on all three fixture clips. This suggests a
useful role for matched calibration, but calibration length/content are
confounded, and teacher-generated captions do not establish video understanding.

![Speech and video diagnostics](../results/research/analysis/multimodal_outcomes.png)

The four-question GSM8K reasoning probes cannot estimate benchmark reasoning
accuracy. At 128 generated tokens, strict-format accuracy is 0/4 for native and
compressed models. Many outputs are capped or untagged. At 512 tokens on the
first question, native DeepSeek produces the correct boxed answer 18 in 368
tokens, while compressed DeepSeek remains unfinished at 512. Better likelihood
than energy therefore does not establish preservation of useful reasoning.

## Current new downstream result and remaining work

Native, energy50 and loss50 seed0 Math-1.5B task evaluations have completed on
all 1,838 PIQA and 2,376 ARC-Easy examples. Raw accuracies are:

| Condition | PIQA | ARC-Easy |
|---|---:|---:|
| Native | 68.66% | 68.69% |
| Energy, 50% KV | 52.39% | 28.03% |
| Loss-aware seed0, 50% KV | 63.71% | 53.20% |

Loss-aware gains 11.32 percentage points on PIQA and 25.17 on ARC over energy,
while remaining 4.95 and 15.49 points below native. This supports damage
reduction on downstream tasks, not native-quality preservation. Calibration
still uses the one-document pilot and seed0 selection remains post hoc. These
are the repository's fixed prompt/scorer results, not a claim of identical
leaderboard settings.

Half-storage initially stopped at its pretrained scoring gate before task outcomes:
0.0021698 score error exceeded the fixed 0.002 bound. All eight control decisions
agreed, which does not establish score equivalence. The failure is preserved;
the baseline now uses independent candidate scoring instead of the optimization.
See CPU_SCORING_AMENDMENT.md. Nine targeted fallback tests passed. Its completed
primary WT2 perplexity is 20.5848 versus native 20.5849; PIQA accuracy is 68.66%
for both; ARC-Easy is 68.64% versus native 68.69% (one fewer correct answer).
These are negligible measured quality differences at half the persistent KV
bytes of the FP32 native cache. They do not establish further savings over a
native GPU FP16 cache or a 50% reduction in total process memory.

The latest retained suite passed 84 tests with one CUDA-only test skipped.
Full-rank, cache reset, cached/whole, byte-accounting
and pretrained scorer checks support the tested computations; they do not prove
every input or research conclusion correct. The initial DeepSeek numerical gate
failure and its subsequent amendment remain preserved.

The sequential queue adds the FP16 storage baseline, full small-model
calibration and complete tasks. Remaining questions include longer reasoning,
larger labeled multimodal controls, external/activation-aware baselines, native
MLA, gated Llama and independent human review. See [CPU_QUEUE.md](CPU_QUEUE.md)
and the [experiment register](EXPERIMENTS.md).

## Completed full CPU calibration: OPT-125M

All 504 reduced-rank calibration trials completed: 168 per seed, 128 documents
of 1024 tokens per seed. All 17 conditions completed 280 WT2 windows, 1,838
PIQA examples and 2,376 ARC-Easy examples. Full-rank/reset checks and cache-byte
reconciliations passed. These local FP32 results are separate from the imported
OPT-1.3B GPU results above.

| OPT-125M condition | Perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|
| Native | 31.7607 | 62.84% | 42.97% |
| Energy, 50% KV | 35.6883 | 62.19% | 42.89% |
| Loss, 50% KV, three-seed range | 34.4710 to 34.9143 | 62.24% to 62.73% | 42.63% to 42.93% |

Loss improves perplexity over energy in all three seeds at 50% and 75% KV.
PIQA differences at 50% favor loss by 0.05 to 0.54 percentage points; ARC
differences are mixed. At 25%, energy perplexity is 53.9323 versus loss
64.0768, 70.1243 and 65.2296: loss is worse in all three seeds. Increasing
calibration to 128 documents did not make the allocation universally superior.
Source: [full OPT table](../results/opt/opt125-full-cpu/summary.csv).
