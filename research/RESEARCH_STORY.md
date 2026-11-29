# When does a better rank budget preserve a model?

> **Status note, November 29, 2026:** this document is a historical snapshot. The current
> results, including the complete Llama-3.2-1B study (Colab L4) and the closed status of
> every unfinished study, are in
> [WHOLE_PROJECT_REPORT.md](../results/research/project-report/WHOLE_PROJECT_REPORT.md) and
> [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md).

Follow-up: the static deployment experiment removes retained full bases and
original K/V weights. See [its separate report](../results/research/static-deployment/REPORT.md)
and [frozen follow-up plan](STATIC_PLAN.md). The original memory findings below
describe the earlier reversible research implementation and remain unchanged.

AI-assisted research working draft. This is a repository study and self-audit,
not independent peer review or a human-verified, submission-ready manuscript.
Numerical tables are regenerated from artifacts; an accountable human still
needs to verify sources, interpretation and publication claims. See
[procedural skills and their citation](SKILLS.md).

## We began with a conditional hypothesis

An SVD can tell us how much weight energy a reduced rank discards. It cannot
tell us, by itself, how much that direction matters for the inputs a model
actually receives. Our hypothesis was that measuring the loss caused by
compressing each layer's K or V projection would give a more useful allocation
than weight energy or a uniform rank, at the same actual KV payload bytes.

There was a reason to expect this to work: calibration observes both weights
and activations. There were also reasons it could fail. One short document can
give a noisy importance estimate. The loss of compressing several projections
together need not equal the sum of compressing each projection separately.
An allocation that preserves ordinary text likelihood may damage a long chain
of reasoning. A speech decoder's self-cache may be a small part of its total
memory. These were testable boundaries, not details to remove after the fact.

[Related work](RELATED_WORK.md) puts this in context: low-rank KV storage,
activation-aware compression and adaptive ranks already exist. Our current
evidence compares three allocation objectives and their failure modes. It does
not establish novelty or superiority over Palu, activation-aware methods,
online subspaces or low-bit cache quantization.

[PLAN.md](PLAN.md) fixes the new CPU experiment design before its compression
outcomes. [AMENDMENTS.md](AMENDMENTS.md) retains subsequent changes, including a
failed numerical gate. Imported teammate results were already known and are
analyzed as historical evidence, not prospective confirmations.

## The first result was a change in what needed doing

Fetching main alone would have missed the teammate's `yash` branch. It contained
a substantive OPT implementation, shared fixed data manifests, a cache-aware
evaluator, and completed OPT-1.3B GPU results. We merged this work into the
separate research branch and reconciled the allocation contract. The local
solver now supports exact equality of cache bytes, with exhaustive small-case
checks. The old less-than-or-equal mode remains available for its earlier callers.

This matters scientifically: a nominally better allocation can be misleading
if it quietly uses a different memory budget or evaluator. The new text adapter
implements the same reset/step/cache-bytes interface. Its factors are prepared
once, and trials switch prefix ranks without reconstructing the whole model.
This makes the comparison feasible and keeps trial bookkeeping consistent.

We chose the actual Qwen2.5-Math parent and DeepSeek R1 distill, rather than
another arbitrary chat model. [The DeepSeek model card](https://huggingface.co/deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B)
identifies the distilled family and its base. The pair gives a relevant training
contrast while fitting local RAM. However, the checkpoints have tokenizer,
configuration and prompting differences. Their comparison cannot isolate
distillation causally. R1-Distill-Qwen uses Qwen attention: testing it is not a
test of native DeepSeek MLA. Audio and video were added as small, separate
questions rather than as evidence that all attention architectures are interchangeable.

The measured loaded parameter counts are 1,543,714,304 for the Math parent and
1,777,088,000 for the distill, despite both carrying a 1.5B model name. The
embedding configuration is one reason not to describe this as an otherwise
identical pair with just a changed training objective.

## Before judging quality, we checked the computation

Native versus full-rank controls ask whether our altered computation recovers
the original model within a declared numerical tolerance. Cached-versus-whole
and reset checks ask whether the result depends incorrectly on the stepping
pattern. Actual byte measurements ask whether the allocation meets its budget.
These controls support only the tested inputs and tolerances, not universal
correctness or bitwise identity.

The initial DeepSeek run stopped: 2 of 4,861,952 cached-versus-whole logit values
failed a strict pointwise test. The greatest failing absolute difference was
0.000110507. Its full-rank whole-prefill comparison had passed. We retained
that failure and added the native model's own chunking drift to the diagnostic,
with explicit absolute, relative and predictive-NLL bounds. The amended run
uses a different directory. This change was post hoc to the numerical control,
before any DeepSeek compressed-quality outcome; it is not an untouched
preregistration. See the original log and gate-2 verification artifacts.

The video processor also initially failed on an installed decoder keyword.
Explicit PyAV frame decoding resolved the input compatibility issue. For each
clip, the prepared-embedding decoder path was checked against the full VLM;
the recorded bridge error was zero. Full-rank NLL controls passed for speech
and video, with absolute differences about 1.17e-7 and 4.37e-7 respectively.
These are quality-preservation controls, not end-to-end speed benchmarks.

## Historical evidence supported the idea, with important qualifications

The imported OPT-1.3B study is the strongest benchmark-scale evidence currently
in this repository: 128 C4 calibration documents per seed, 1024-token contexts,
three seeds, 280 WikiText-2 windows, 1838 PIQA validation and 2376 ARC-Easy test
examples. At 50% cache payload, energy PPL is 17.6674; loss-aware PPL is about
17.37--17.39. Uniform is 18.114 and native about 16.803. The loss-aware allocation
therefore reduces the damage of compression; it does not restore native quality.
Task accuracies must be read alongside likelihood, and their small changes are
not independent proof of a broad improvement. See
[the imported metrics](../results/opt/opt-1p3b/summary.csv).

We recomputed these summaries and reviewed their provenance; we did not rerun
the pretrained OPT GPU study. Its missing per-example dumps prevent a defensible
paired uncertainty estimate from the retained summary alone. The recorded
runtime versions also differ from the teammate's requirements minima. Original
versions remain recorded rather than being silently presented as our CPU stack.
OPT-2.7B has verification and partial calibration, not completed quality results.

The historical Qwen pilots are more limited: they compare uniform and energy
on a repeated short, in-domain text and lack held-out loss-aware measurements.
An audit also found that their latent cache is FP32 while model execution is
BF16. For Qwen-3B at 512 tokens, the reported 75% latent payload is 28,311,552
bytes, whereas the geometry-derived native BF16 payload is 18,874,368 bytes.
Thus the 75%, 50% and 25% rank settings correspond to 150%, 100% and 50% of
that native BF16 payload. This comparison concerns payload, not measured peak
process memory. Within-method equal-byte comparisons remain informative, but
the nominal rank reduction cannot be called the same native-cache memory saving.
[The dtype audit CSV](../results/research/analysis/historical_qwen_dtype_audit.csv)
shows the calculation for all three checkpoints.

## The Math parent showed why a single favorable budget is not enough

The complete bounded Math-parent sweep includes 17 conditions. Native NLL is
3.77392. At the prespecified 50% primary budget, energy gives 9.26181 and
uniform 9.09666; loss-aware allocation gives 4.50977, 4.77491 and 5.08846.
All three seeds improve substantially over the energy comparator on these
twelve windows, at the same 3,670,016-byte payload. Yet every loss allocation
still damages quality relative to native. This is successful damage reduction,
not lossless compression.

At 75%, the ordering reverses. Energy NLL is 3.85977; loss-aware NLL is 3.99975,
3.92331 and 4.18399. Energy wins all three comparisons. Uniform is much worse
at 6.35060, so nonuniform allocation matters, but measured single-unit loss
does not reliably choose the best jointly compressed model. At the forced
25% minimum every method has NLL 10.34060 and the same ranks by construction.

The evidence supports the stated primary-budget hypothesis on this checkpoint
and sample and contradicts its universal version across budgets. Small-sample
calibration noise and nonlinear joint effects are plausible reasons for the
reversal. The joint-calibration diagnostic tests the additive prediction
directly; it does not turn those plausible explanations into identified causes.
All seed/budget outcomes and conditional paired-window intervals are retained
in the generated tables and original comparison JSON.

## The distill repeated the primary win, with a different secondary pattern

The complete DeepSeek-R1-Distill-Qwen sweep has the same geometry, rank grid,
selected token IDs and 17 conditions. Native NLL is 4.49925. At 50%, energy is
8.91205 and uniform 8.94079; loss-aware seeds give 5.61484, 5.95229 and 5.78476.
All three directional comparisons favor loss calibration at exactly the same
3,670,016 cache bytes. Every compressed result is still worse than native.

At 75%, energy NLL is 5.15152; loss gives 4.76236, 5.21869 and 5.07071. Two
seeds win and one loses. At the forced 25% endpoint all methods have NLL
10.52821. This differs from the Math parent's three losses at 75%, but it does
not isolate a causal effect of distillation: the checkpoints bundle training,
embedding-tying and other configuration differences. Native scores on this
small text sample do not rank the models' overall reasoning usefulness.

The primary directional hypothesis therefore succeeds on both checkpoints'
fixed pilot sample across three calibration seeds each. These are six contrasts
on shared data, not six independent population replications. The secondary
budget results reject a universal “loss-aware always wins” interpretation.

Within the 50%-rank unit curves, the energy-versus-measured-loss Spearman
correlations range from 0.106 to 0.503 for the parent and approximately -0.004
to 0.350 for the distill. These descriptive, dependent-layer correlations vary
with calibration seed. They show that weight energy does not supply a stable
ordering of the sampled predictive sensitivities. They neither establish
causation nor validate the sum of those sensitivities as a joint-loss predictor.

![Quality across all retained budgets; each panel has its own protocol and scale](../results/research/analysis/allocation_quality.png)

The figure includes every declared budget. Error bars for loss allocation show
the range of three calibration seeds, not confidence intervals. The OPT panel
is imported and uses a different grid/protocol; panels are not pooled.

## The surrogate failed on its own calibration sample

Scoring the selected joint allocations gave a more direct diagnosis than
speculating from held-out results alone. At 50%, the parent's summed single-unit
surrogate predicted calibration NLL improvements of 0.268--0.328 nats. The
jointly compressed model instead increased calibration NLL by 0.462--0.663.
Its positive interaction residuals were 0.761--0.930 nats. Thus the additive
prediction had the wrong sign even on its own calibration sample for all seeds.
Held-out domain shift is not the only explanation available for prediction error.

At 75%, residuals were also positive, 0.280--0.354 nats; at 25%, the sum instead
overpredicted damage by 1.83--2.63 nats. Nonadditivity is not a constant penalty
that can simply be subtracted. The solver can be exactly right about its
specified objective while that objective is wrong about joint model behavior.
These measurements do not identify particular interacting layers or eliminate
calibration noise; they directly delimit the surrogate assumption.

The distill shows the same wrong-sign pattern at 50%: predicted calibration
changes are -0.044 to -0.915 nats, whereas observed joint changes are +0.542
to +1.261. This further limits the additive interpretation even though its
chosen allocations beat energy on the sampled held-out text.

The distinction is useful: a unit score can help choose which projections to
protect under a tight budget while badly predicting the magnitude or even sign
of the combined loss. Our 50% results support decision usefulness on this
sample, not a calibrated additive model of the network's joint behavior.

## Two simple repairs did not remove the reversal

After seeing the 75% parent reversal, amendment A6 fixed two post hoc
interventions: clip negative single-unit estimates to zero, or retain raw
estimates while forbidding any rank below 50%. The total budget stayed 75%,
all three original seeds were evaluated, and the primary results were preserved.

| Calibration seed | Original loss NLL | Clip negative estimates | Minimum 50% unit rank | Energy NLL |
|---|---:|---:|---:|---:|
| 0 | 3.99975 | 4.02379 | 3.97821 | 3.85977 |
| 1 | 3.92331 | 4.31304 | 3.93077 | 3.85977 |
| 2 | 4.18399 | 5.04652 | 4.03821 | 3.85977 |

Zero-clipping worsened every seed. The rank floor helped two seeds, worsened
one slightly, and never beat energy. Energy's own 75% allocation already avoids
the 25% unit ranks. Aggressive isolated cuts are therefore a useful sensitivity
to test, but prohibiting them is not a complete solution. Similarly, negative
estimates alone do not support a successful universal zero-clipping repair.
Clipping also changes ties and relative preferences; these outcomes do not
identify whether particular negative estimates were noise or useful information.
Every exploratory result is retained rather than selecting a replacement win.

## The reasoning probe exposed a metric boundary

For the Math parent, the four-question gold-target-prefix NLL is 1.36098 native,
6.69982 uniform, 7.50073 energy, and 2.25344--2.74610 across loss-aware seeds
at 50%. Loss calibration transfers better than energy to this likelihood proxy,
but remains worse than native. One target is truncated at 128 tokens, so this
is not complete-answer likelihood for every question.

The prespecified strict-format generation score is 0/4 for both native and
loss seed 0. The raw outputs show why that is not an equivalence result: native
has two capped responses, whereas compression has four; native's first response
actually states the correct answer of 18 dollars but omits the requested tag. A separate,
explicitly post hoc last-number sensitivity score gives native 1/4 and loss 0/4.
Neither score manually grades mathematical reasoning. Last-number extraction
can also mistake a contradictory or intermediate number for an answer, and
capped responses remain censored in both analyses.

The single 512-token diagnostic does not rescue the compressed first answer:
it stops after 259 tokens with an incorrect last number, while native repeats
its correct untagged answer in 98 tokens. This is suggestive output damage,
not a population estimate from one question. The strict and supplementary
scores are both retained. [The pinned harness reference](harness_reference.json)
documents the precedent for separate strict/flexible extraction; we did not
reproduce its few-shot GSM8K protocol. A larger, model-appropriate prompting
and decoding study is needed to answer useful reasoning preservation properly.

For the distill, gold-prefix NLL is 1.84653 native, 6.82194 uniform, 6.98924
energy, and 2.42337--3.18437 for loss-aware seeds. The likelihood comparison
again favors loss calibration over energy while remaining worse than native.
One gold target is capped. All four native and all four loss-seed-0 generations
hit the 128-token limit, so their strict and supplementary scores are both 0/4
under that resource budget. This does not identify their uncensored accuracy.

The first-question 512-token diagnostic separates them: native finishes with
the correct boxed 18 in 368 tokens; compression remains unfinished at 512.
The baseline is therefore capable on this example, and the short cap had hidden
that success. The compressed result is evidence of damage under this larger
budget on one question, not proof that every reasoning task fails. Taken together,
the probes do not establish preservation of useful reasoning. They show why
text-likelihood wins and equal short-cap scores cannot substitute for generated
task evaluation with suitable lengths and scoring.

## The speech result separated likelihood, recognition and memory

Whisper-tiny runs locally on real recordings from a small LibriSpeech test
fixture. Six recordings provide two calibration examples for each of three
seeds, and eight other recordings are evaluated. They come from a narrow fixture
with a shared speaker; these are not official LibriSpeech benchmark results.
We compress only the four-layer decoder's self-attention KV and retain native
cross-attention KV and encoder features. Greedy decoding has a 64-token cap and
a declared simple word normalization, rather than the official benchmark scorer.

Native transcript NLL is 1.56177 with WER 0.12422. At 50% self-KV, both uniform
and energy select the same ranks: NLL 1.76049, WER 0.13043. Loss-aware NLL is
1.69610, 1.61443 and 1.61976 across seeds, a directional improvement over energy
in all three. WER is 0.13043, 0.13043 and 0.10559: better likelihood does not
translate into consistent recognition gains. It is not justified to average
away the two unchanged WER outcomes and announce universal task preservation.

At 75%, the loss-aware result reverses for two seeds: their NLLs are 1.65547
and 1.57616 against energy's 1.57421; seed 2 is slightly better at 1.57294.
The first seed's degradation is meaningful to the hypothesis. One plausible
explanation is noisy calibration interacting with an additive approximation;
the present design does not isolate that explanation. More calibration speech
and multiple speakers are the direct next intervention.

At 25%, all units are forced to the minimum rank. Every method therefore has
the same allocation and NLL 5.47780/WER 0.86335. This shows severe compression
damage at the boundary, not a null test of the allocation hypothesis. A finer
grid below and above the boundary is needed to compare strategies there.

The memory story is equally important. Each example retains 18,432,000 bytes of
cross-attention KV plus 2,304,000 bytes of encoded features. The native
self-cache for the first evaluated utterance is only 294,912 bytes. Halving
that self-cache saves 147,456 bytes, about 0.79% of self-plus-cross KV in this
example. The encoder features and weights are additional. A true 50% targeted
self-cache saving is not a 50% total ASR memory saving. All per-utterance counts
are in [speech_memory.csv](../results/research/analysis/speech_memory.csv).
Aggregating the same self-plus-cross payload over all eight evaluated examples
gives only a 1.54% reduction; this aggregation is a payload calculation, not
simultaneous-batch peak memory.

## Video calibration improved preservation, not established understanding

SmolVLM2 receives two fixed endpoint frames from each actual video, at the same
preprocessing settings for every method. One archery clip calibrates the ranks;
three other public fixture clips evaluate them. The native model generates a
caption prefix capped at 16 tokens for each clip. These prefixes and the native distribution are
pseudo-references: KL measures fidelity to that teacher, and NLL measures how
likely its captions remain. A mistaken native caption can still be preserved.

At exactly 8,847,360 decoder-KV bytes per evaluated clip (half the native
17,694,720), uniform NLL/KL are 7.43225/5.94813 and energy 7.55120/6.12432.
Loss allocation with text-only calibration gives 2.83802/1.74039; video-matched
calibration gives 2.44631/1.32000. The matched condition improves both outcomes
on each of the three clips. This is a directional success for the tested
calibration comparison, while its KL remains substantially above native zero.
No method has demonstrated lossless compression or correct video answering.

The natural interpretation is that calibration exposed the decoder to visual
features that matter during evaluation. A competing explanation remains: the
video calibration prompt is also longer than the text-only prompt, and both use
the same video-derived caption. The experiment does not independently separate
visual content, prompt length and target conditioning. A length-matched text
control, more calibration clips and naturally labeled video-QA examples are
needed before calling this a causal modality effect. Public fixtures may share
underlying content and are not representative independent benchmark samples.

The vision encoder and its projected features are not compressed. Frame count
and resolution therefore remain fixed rather than being used as hidden memory
savings. Their byte counts are reported separately in the video manifest.

![Video preservation, speech recognition and separated memory payloads](../results/research/analysis/multimodal_outcomes.png)

Video dots are the three fixture clips; bars mark their means. Speech memory
shows one short utterance's payload and encoded features, excluding weights,
SVD bases and workspaces. It is not a process-memory comparison.

## What remains bounded even after a pilot completes

The new text pilots use one C4 document per calibration seed and twelve
128-token WikiText-2 windows. This is deliberately much smaller than the shared
full protocol. Windows are aligned across methods within a checkpoint, but
tokenizer compatibility was checked rather than assumed: all selected evaluation
and calibration token-ID sequences are exactly equal for this pair, as recorded
in `tokenization_audit.json`. This does not prove identical whole tokenizers or
model/prompt configurations. We retain within-model deltas as our estimand,
rather than ranking models from raw PPL on this small text sample. Conditional
paired bootstrap intervals describe this fixed small sample; dependent windows
and only three calibration seeds do not support population significance claims.

The speech/video SVD factors were computed in memory. Their immutable weight
revisions and spectra are recorded, but the original factor tensors were not
persisted and hashed. Text factors are persisted and hash-checked. This is an
explicit multimodal provenance gap, not a reason to claim a complete audit trail.
Model/data revisions, selected examples, preprocessing, environment and code
state are retained in manifests. Download caches and credentials are excluded
from version control. The hash inventory attests to file identity, not human
scientific verification.

The audit caught a Windows portability issue: CRLF and LF encodings give
different file hashes for the same parsed data manifest. Exact CPU input
manifest bytes are retained under `results/research/input-manifests`; their
LF-normalized hashes match the imported OPT manifest hashes. The raw-document
hashes and selected JSON records agree. Research evidence is stored without
Git newline conversion, so its recorded byte hashes survive cross-platform
checkout. This is a provenance-format difference, not a changed data sample.
Inventory entries for historical text artifacts explicitly use canonical LF
hashes, preserving their existing Git behavior without rewriting teammate files.

CPU jobs overlap, so their wall times are not fair comparative latency results.
Our adapter reconstructs K/V for attention and preserves factor storage; payload
savings need not imply a lower peak memory or faster inference. Those are
separate measurements for a controlled GPU deployment study.

The short-context text pilots make this limitation concrete. The geometry of
each checkpoint's full U/S/Vh factors implies 102,817,792 bytes of tensor
payload, whereas halving the 128-token cache saves only 3,670,016 bytes.
The factors alone cost about 28 times that cache saving; prepared bases and
workspaces add more. A derived lower-bound break-even length is about 3586
tokens if everything else were equal. This is not a measured peak-memory
result, and that bound is optimistic because it excludes the other overheads.
The current persistent full-basis research implementation therefore does not
demonstrate a net short-context memory reduction. Deployment would require
careful static factor trimming/weight disposal or longer-context evidence,
with new correctness and peak-memory measurements.

The imported OPT GPU probe provides an actual, separately sourced peak measure:
native reports 3,026,249,728 CUDA-allocated bytes, while 50% loss seed 0 reports
3,737,192,448, about 23.5% higher. The cache itself shrinks from 192 to 96 MiB.
The implementation retains 768 MiB of full prepared bases, consistent with a
higher overall allocation despite the 96 MiB cache saving. These are imported
one-window chunked-NLL allocation probes, not our independent GPU reproduction
or an end-to-end task peak.

Its legacy `factor_bytes=402,653,184` at 50% describes hypothetical
prefix-trimmed bases, not the full resident bases used by that implementation.
We preserve the original files and identify the discrepancy in
`imported_opt_memory_audit.csv`. Future OPT evaluations now report actual
`prepared_basis_bytes` alongside an explicit interpretation of the legacy
nominal field. A regression test checks that changing rank leaves full-basis
residency unchanged and uninstalling removes those prepared model bases.

## A stronger next study follows the failures

The next use of GPU access should expand calibration and held-out evaluation,
measure generated reasoning with realistic lengths, test more speakers and
natural video-QA labels, and measure peak memory under controlled execution.
Only then should a larger model be used to test a specific remaining question.
[The resource/model plan](README.md#if-gpu-access-becomes-available) distinguishes
the small text pair from native MLA and larger audio models and gives the
architectural changes needed. No cloud GPU was purchased or assumed.

The useful conclusion will be conditional: where loss-aware allocation wins,
where it fails, and which proposed mechanism the next intervention can test.
An exact solution of the allocator's surrogate is evidence about a constrained
optimization problem. It is not proof that its prediction of a model's behavior,
or the overall research program, is optimal.

## Which hypothesis survived?

The narrow, prespecified claim survived this text pilot: at 50% actual cache
payload, loss-aware allocation beats the declared energy comparator for each
checkpoint and calibration seed on the fixed held-out sample. The universal
claim failed: the Math parent reverses at 75%, the distill varies by seed, and
speech likelihood/recognition do not move together consistently. The video
condition favors matched calibration on its three fixtures, with the stated
length/content confound and teacher-preservation limitation.

The additive prediction assumption failed directly on the parent's own
calibration sample, even where the resulting allocation remained useful against
energy. The two post hoc repairs did not solve its 75% reversal. This separates
a useful allocation heuristic from an accurate model of joint compression loss.

The cache-payload accounting succeeded, while a broader deployment-memory claim
did not: retained factors dominate these short text contexts, untargeted speech
cross-KV dominates the ASR cache, and the imported OPT peak is higher. Reasoning
generation also requires its own suitable decoding budget and scoring analysis;
likelihood improvements alone cannot establish preservation of useful answers.

What we achieved is an integrated, tested experiment pipeline, explicit positive
and negative evidence, and a sharper set of follow-up questions. The remaining
full-protocol, external-baseline, long-generation and independent-review tasks
are substantive research work, listed explicitly rather than labeled complete.

## Completed static follow-up: the memory improvement has a quality cost

The static follow-up completed all 18 memory probes and all three full WikiText-2 conditions, with 292 windows each. The primary expanded subset excludes 12 blocks overlapping the original pilot, leaving 280 windows and 286,440 scored tokens per condition. Its perplexities are 20.5849 native, 15,744.0458 energy50, and 53.6912 loss50 seed0. Loss-aware allocation strongly reduces damage relative to energy but still has about 2.61 times native perplexity. This is not satisfactory native-quality preservation.

The static implementation also reduced median OS-recorded peak working-set memory by about 57.4 MiB (0.86%) at 1024 tokens in the separate controlled prefill/decode probes. The NLL-evaluation processes independently recorded lifetime peaks of 8,276,320,256 bytes native and 8,212,127,744 bytes loss50, a different workload whose timings and operating-system conditions should not be pooled with those probes.

The stronger conclusion is therefore mixed: the implementation now demonstrates a modest real process-memory reduction and the allocation advantage extends beyond the small pilot. The quality cost is large relative to the sub-1% memory saving in this setup, so the current 50% configuration is not a compelling deployment tradeoff. The full calibration protocol, task suite, independent replication and human verification remain pending. See [the completed report](../results/research/static-deployment/REPORT.md) for all outcomes and limitations.
