# Loss-aware rank allocation for SVD-latent KV caches: whole-project report

Status as of 2026-11-27. AI-assisted working report written from audited artifacts.
It is not independent review, not human-verified, and not submission-ready.
Generated companions: [REPORT.md](REPORT.md) (job ledger and tables),
[OPT_SUPPLEMENT.md](OPT_SUPPLEMENT.md), [latest GPU session](../throughput/campaign/20261127T202445Z/SUMMARY.md).

## 1. Hypothesis and the three questions

Each attention layer's K and V projections are factored by ordinary weight SVD, and
the cache stores rank-r latents instead of full K/V. At a fixed number of cache
bytes, the ranks must be split across layers and K/V. **Hypothesis:** choosing
per-unit ranks from measured calibration loss (sum of single-unit damage, solved
exactly) beats equal ranks (uniform) and spectral energy at the same bytes.

Three questions are kept separate: (Q1) does loss-aware beat energy at equal bytes?
(Q2) does any compressed model preserve native quality? (Q3) do cache savings turn
into real memory or speed gains? Compare methods only within a model and protocol.

## 2. Evidence base

| Tier | Studies | Protocol |
|---|---|---|
| Full protocol (strongest) | OPT-125M (local CPU, FP32), OPT-1.3B and OPT-2.7B (teammate GPU, FP16, imported), Qwen2.5-0.5B (RTX 3080 Ti, FP32, audited) | 128 C4 calibration documents x 3 seeds, 1024 tokens, 25/50/75% budgets, full WikiText-2 (280-292 windows), PIQA (1,838), ARC-Easy (2,376) |
| Pilots | Qwen2.5-Math-1.5B, DeepSeek-R1-Distill-Qwen-1.5B (CPU) | 1 calibration document per seed, 12 WT2 windows of 128 tokens |
| Follow-ups | Math full held-out + tasks + static memory + FP16 storage (CPU) | Pilot ranks (seed0 chosen post hoc), full WT2/tasks, 18 process-memory probes |
| Fixtures | Whisper-tiny (8 clips), SmolVLM2 (3 clips), 4-question GSM8K probes | Small, narrow, diagnostic only |

All numerical controls (full-rank equivalence, cached-vs-whole, reset, byte
reconciliation) passed after recorded amendments; validators pass on saved outcomes.

## 3. Q1: does loss-aware allocation beat energy?

![All completed full-protocol studies](../throughput/campaign/20261127T202445Z/figures/full_protocol_quality.png)

*Perplexity relative to native for every budget and seed; data in
`full_protocol_quality_source.csv`. Panels use different devices and precisions.*

| Study | 75% | 50% | 25% |
|---|---|---|---|
| OPT-125M CPU | loss wins PPL (3/3 seeds) | loss 34.47-34.91 vs energy 35.69 (native 31.76) | **energy wins**: 53.93 vs loss 64.08-70.12 |
| OPT-1.3B GPU | loss wins PPL (3/3) | loss 17.37-17.39 vs energy 17.67 (native 16.80); PIQA/ARC gains with paired intervals excluding zero for all seeds | loss narrowly wins PPL |
| OPT-2.7B GPU | loss wins PPL, tasks within noise | loss 14.57-14.72 vs energy 14.95 (native 14.33) | **energy wins**: 19.01 vs loss 21.21-24.53; PIQA -3.8 to -7.6 pp, ARC -5.1 to -9.6 pp (all seeds) |
| Qwen2.5-0.5B GPU | loss 1.23-1.25x native vs energy 2.67x | loss 4.1-4.4x vs energy 211x; PIQA 60.7-61.5% vs 53.9% | loss 82-93x vs energy 290x |
| Math-1.5B pilot | **energy wins** (3/3 seeds) | loss NLL 4.51-5.09 vs energy 9.26 | identical by construction (min ranks) |
| Distill-1.5B pilot | loss wins 2/3 seeds | loss NLL 5.61-5.95 vs energy 8.91 | identical by construction |

**Verdict: conditional support.** Loss-aware wins at 50% in every model and seed
tested, and dramatically on the GQA Qwen models where energy collapses. It is not
universally better: energy wins at 25% on OPT-125M and OPT-2.7B, and at 75% on the
Math pilot.

![Paired loss vs energy contrasts](figures/opt_paired_contrasts.png)

*OPT per-window/per-example paired contrasts on recovered evidence; bars are
conditional descriptive bootstraps, not population confidence intervals.*

## 4. Why it fails where it fails: the additive surrogate

The solver optimises the sum of single-unit losses. Realised joint damage departs
from that sum: on OPT-2.7B at 25% the predicted calibration dNLL is 0.053-0.055 nats
against realised WT2 dNLL 0.39-0.54 (~7-10x), and the allocator pushes 26-27 of 64
units to minimum rank versus 7 for energy. On the Math pilot at 50% the prediction
even has the wrong sign on its own calibration sample. Two post hoc repairs (clip
negative estimates; 50% rank floor) did not fix the Math 75% reversal. Interaction
between truncated units is the leading explanation; it is not isolated
experimentally, and calibration/evaluation data also differ.

![Surrogate vs realised](figures/opt_surrogate.png)

## 5. Q2: is native quality preserved?

No compressed condition preserves native quality across tasks at 50% or below.
OPT at 75% is near-lossless in perplexity for all methods (OPT-1.3B/2.7B <=0.8%,
OPT-125M <=1.9%). Qwen2.5-0.5B loses 3-6
PIQA/ARC points even at 75%. Math at 50% (pilot ranks) has 2.61x native perplexity
and loses 5 PIQA / 15.5 ARC points. FP16 storage of the FP32 cache is essentially
lossless (Math PPL 20.5848 vs 20.5849; Qwen0.5B identical PPL), so the simple
precision baseline is strong; it does not halve a cache already stored in FP16.

## 6. Q3: real memory or speed?

Not demonstrated. Static CPU deployment saved 57 MiB (0.86%) of process memory at a
large quality cost. The imported OPT GPU implementation raised peak allocation
~23.5% because it keeps full prepared bases. GQA caches are small relative to
weights; speech self-KV is ~1.5% of self-plus-cross KV. GPU memory probes have not
run (§8).

![Math quality vs process memory (CPU)](../analysis/static_quality_memory.png)

## 7. Other modalities and reasoning (fixtures; diagnostic only)

Whisper-tiny: loss improves transcript NLL in all seeds but WER only in one
(10.56% vs 13.04%). SmolVLM2: video-calibrated loss preserves the native teacher
best (KL 1.32 vs energy 6.12), confounded by prompt length/content and not labeled
video QA. GSM8K four-question probes: strict accuracy 0/4 everywhere under short
caps; no reasoning conclusion. See [multimodal figure](../analysis/multimodal_outcomes.png).

## 8. GPU systems work on the RTX 3080 Ti

Pilots passed numerical gates for 0.5B and three 1.5B models; FP32 Qwen2.5-3B does
not fit in 12 GB. The full Qwen2.5-0.5B study completed. The Math-1.5B full study is
partial (seed 0, 412/1,176 trials) after thermal throttling on November 10.

On November 27 a guarded batching benchmark found **no throughput gain**: resident
batch 1/2 ran at 0.99x legacy speed in the full-rank case, and batch 2 left 0.70 GiB
VRAM free. The GPU guard then stopped the run as the card heated 54 -> 89 C in ~60 s
at ~395 W (fans now working). Sustained work needs an owner-side cooling or power
decision; the project's 85 C stop rule is not relaxed.

![Benchmark](../throughput/campaign/20261127T202445Z/figures/benchmark_full_case.png)
![Thermal trip](../throughput/campaign/20261127T202445Z/figures/thermal_trip.png)

## 9. What remains, and what it would change

| Work | Status | Why it matters |
|---|---|---|
| Full Math-1.5B and Distill-1.5B | partial / deferred | Whether the pilot 50% advantage and 75% reversal survive full calibration |
| GPU memory probes (Qwen0.5B, Math, Distill) | deferred / blocked | Whether cache savings reduce real GPU memory/latency |
| 100-question, 3-draw reasoning | blocked on full studies | Whether likelihood gains preserve capped answers |
| Activation-weighted bases | blocked on full studies | Basis choice versus allocation rule |
| Multi-speaker Whisper, length-matched video | deferred | Robustness of fixture signals |
| Base Qwen2.5-1.5B | deferred | Within-family robustness |
| Qwen2.5-3B, Llama-3.2-3B (FP32) | blocked on 12 GB | Need a >=24 GB GPU |
| Llama-3.2-1B | blocked: no HF token readable on host | Third architecture family |
| Matched external baseline, native MLA, labeled video QA | not started | Competitive, architecture-specific and video-understanding claims |
| Independent reproduction, human source/claim review | people required | Scientific validation; cannot be self-certified |

## 10. Limitations

Imported OPT-1.3B/2.7B results are audited and their per-example dumps recovered,
but not independently rerun. Hardware/precision differ across panels (CPU FP32, GPU
FP16, RTX 3080 Ti FP32); timings from throttled or guard-stopped runs are not
latency evidence. Three seeds give outcome ranges, not confidence intervals.
Corpus windows are dependent; paired intervals are conditional on the fixed sample.
Several pilot choices (Math seed0, post hoc repairs) were made after seeing outcomes.
Fixture studies are tiny and confounded. Some evaluation data were inspected before
later studies, so none of the GPU follow-ups are untouched confirmatory tests.
