# Research plan: allocating latent KV memory across text and modalities

Status: prospective CPU pilot plan, frozen in version control before inspecting
the new pretrained compression outcomes. This is a local experiment plan, not
an external preregistration. Imported teammate outcomes were already known.

## Starting hypothesis

At equal actual KV payload bytes, allocating rank according to measured
calibration loss can preserve held-out quality better than allocating by
discarded singular-value energy or uniformly. Weight energy is input-independent;
loss sensitivity may depend on the model's training and on input modality.

The hypothesis is conditional, not universal: the single-unit additive loss
surrogate may fail under strong compression, interactions, or noisy calibration.
The exact solver optimizes only that surrogate on its declared grid. It does
not prove globally optimal model quality or an optimal research design.

## Planned experiments and decision rules

| ID | Question | Comparator and outcome | Evidence needed |
|---|---|---|---|
| E0 | Does the compressed path represent the intended computation? | Native vs full-rank logits/NLL; whole vs cached decode; exact byte equality | Pretrained controls and independent cache resets before compression comparisons |
| E1 | Do historical results support the allocation hypothesis? | Audit imported OPT/Qwen tables and provenance | Recompute summaries; distinguish imported outcomes from independent reproduction |
| E2 | Does loss-aware allocation outperform energy on the parent and reasoning distill? | Qwen2.5-Math-1.5B and DeepSeek-R1-Distill-Qwen-1.5B; held-out delta NLL at 50% primary, 75/25% secondary | Matched actual bytes within each model, same raw evaluation selection, three calibration seeds |
| E3 | Does compression preserve useful reasoning? | Gold reasoning-answer likelihood and bounded generated final-answer accuracy | Explicit prompt/decoding limits; report truncation and small-sample uncertainty; NLL alone does not answer this |
| E4 | Does visual calibration preserve video-conditioned outputs better than text calibration? | Same SmolVLM2 decoder and byte caps; compare calibrated allocations on held-out video inputs | Native/full-rank verification, fixed frames/resolution, held-out clips and output-distribution/task metrics |
| E5 | Does the allocation idea extend to speech decoding? | Small pretrained speech model; decoder self-/cross-attention KV and transcript likelihood/recognition | Separate encoder features from KV, model-specific adapter checks and actual speech/transcript inputs |
| E6 | Does the method extend to native MLA or large audio/video models? | Native-MLA cache and larger multimodal checkpoints | New architecture-specific adapters and adequate resources; not inferred from R1-Distill-Qwen |

For E2, a negative loss-minus-energy held-out mean NLL is a directional pilot
success for that checkpoint/seed/budget; a positive value is a directional
failure. Report all rows, including reversals and every prespecified budget.
No universal success is inferred from selected favorable rows. Seed stability
and held-out sampling uncertainty are different quantities.

## CPU execution scope

The user explicitly chose CPU-only. The machine has about 32 GB RAM and an
Intel i5-1334U; the active Torch build has no CUDA support. No cloud spend is
authorized or assumed. The text CPU pilot uses FP32, 128-token sequences,
one fixed shared-manifest C4 document per calibration seed, three seeds and
12 evenly spaced WikiText-2 test windows. Rank fractions are 25/50/75/100%,
with exact 25/50/75% payload budgets. These bounded choices were declared
before inspecting new outcomes; they are not the full 128-document/1024-token
protocol and cannot establish generalization across corpora or checkpoints.

All sampled raw documents retain the teammate manifests and hashes. Tokenization
is checkpoint-specific. Raw PPL is not compared across different tokenizers;
we compare within-model changes. The parent/distill comparison includes actual
configuration/tokenizer differences, so post-training is not an isolated causal
intervention. Use the actual Math parent, not generic Qwen2.5-1.5B.

Multimodal CPU experiments start with small checkpoints and explicitly bounded
samples. Any diagnostic fixtures, pseudo-labels, or teacher-preservation metrics
will be labeled as such, not presented as natural benchmark accuracy. Dataset
or model access failures are recorded, not silently substituted.

## Analysis and mechanisms

Save per-window/per-example results, not just aggregate scores. Compute paired
effects on aligned units and descriptive bootstrap intervals where possible.
Do not treat tokens or repeated calibration seeds on the same held-out corpus
as independent experiments. Fixed sampled windows may be dependent; their
bootstrap interval is conditional and exploratory, not a population guarantee.
Do not manufacture p-values from aggregate teammate results without per-example
data. Multiple budget/model comparisons are reported together without selecting
only significance. No equivalence claim follows from an inconclusive interval.

Mechanism checks include retained energy, selected K/V ranks, layer patterns,
calibration-vs-held-out surrogate error, and seed variation. These can suggest
explanations; correlations do not identify a causal mechanism. Stronger tests
would intervene on calibration size/domain or hold other factors fixed.

## Audit and reporting contract

Every run records immutable model/data revisions, exact config, factors and
manifest hashes, code commit/dirty state, environment, runtime, sample selection,
actual cache bytes and separate metadata. Per-unit sensitivity is checkpointed
for resumption. Existing output is reused only under the same specification.
Failed checks stop that experiment and are reported.

The final narrative begins with the hypothesis, follows the evidence in order,
and separates observations, interpretations, competing explanations and next
tests. It is an AI-assisted research working draft, not independent peer review,
human-verified scholarship or a submission-ready manuscript. Accountable human
verification remains explicit. No claim of a universally best or optimal method
will be made from this finite pilot.
