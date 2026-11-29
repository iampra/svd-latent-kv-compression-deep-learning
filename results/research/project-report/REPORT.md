# KV compression: evidence, hypotheses and remaining work

AI-assisted working research report. Human source verification, independent reproduction and submission approval remain pending.

## Starting hypothesis

At equal persistent KV bytes, measured calibration-loss damage may choose better per-layer K/V ranks than uniform allocation or weight singular-value energy. We separately ask whether native model quality is preserved and whether actual process/device memory and latency improve. Ordinary SVD rank allocation and activation-weighted bases are different interventions.

## Reading the evidence

Lower NLL/perplexity, WER and teacher KL are better; higher task accuracy is better. Perplexity is not accuracy. Compare methods within the same checkpoint, tokenizer, context, precision, dataset and runtime. Three-seed ranges are not confidence intervals. Corpus windows and repeated reasoning samples are dependent; use paired question/window analyses conditionally, not pooled population significance. Teacher KL is preservation of a model, not human-ground-truth accuracy.

## Existing completed and partial research

Historical imported OPT-1.3B GPU results and local CPU studies have separate provenance. Their results are not an independently repeated GPU experiment. The CPU FP16-storage control halves FP32 persistent KV storage; it offers no additional halving over a native FP16 cache.

### math-parent-cpu

Completed bounded study.

| Condition | NLL | Perplexity |
|---|---:|---:|
| uncompressed | 3.77392 | 43.55050 |
| full_rank | 3.77392 | 43.55051 |
| uniform_b75 | 6.35060 | 572.83709 |
| energy_b75 | 3.85978 | 47.45468 |
| uniform_b50 | 9.09666 | 8925.42164 |
| energy_b50 | 9.26181 | 10528.22320 |
| uniform_b25 | 10.34060 | 30964.66646 |
| energy_b25 | 10.34060 | 30964.66646 |
| loss_b75_seed0 | 3.99975 | 54.58436 |
| loss_b50_seed0 | 4.50977 | 90.90097 |
| loss_b25_seed0 | 10.34060 | 30964.66646 |
| loss_b75_seed1 | 3.92331 | 50.56757 |
| loss_b50_seed1 | 4.77491 | 118.49993 |
| loss_b25_seed1 | 10.34060 | 30964.66646 |
| loss_b75_seed2 | 4.18399 | 65.62716 |
| loss_b50_seed2 | 5.08846 | 162.13997 |
| loss_b25_seed2 | 10.34060 | 30964.66646 |

### deepseek-distill-cpu-gate2

Completed bounded study.

| Condition | NLL | Perplexity |
|---|---:|---:|
| uncompressed | 4.49925 | 89.94950 |
| full_rank | 4.49925 | 89.94944 |
| uniform_b75 | 7.30817 | 1492.43884 |
| energy_b75 | 5.15152 | 172.69457 |
| uniform_b50 | 8.94079 | 7637.19878 |
| energy_b50 | 8.91205 | 7420.87828 |
| uniform_b25 | 10.52821 | 37354.47176 |
| energy_b25 | 10.52821 | 37354.47176 |
| loss_b75_seed0 | 4.76236 | 117.02200 |
| loss_b50_seed0 | 5.61484 | 274.46902 |
| loss_b25_seed0 | 10.52821 | 37354.47176 |
| loss_b75_seed1 | 5.21869 | 184.69162 |
| loss_b50_seed1 | 5.95229 | 384.63328 |
| loss_b25_seed1 | 10.52821 | 37354.47176 |
| loss_b75_seed2 | 5.07071 | 159.28781 |
| loss_b50_seed2 | 5.78476 | 325.30287 |
| loss_b25_seed2 | 10.52821 | 37354.47176 |

### audio-whisper-tiny

Completed bounded study.

| Condition | NLL | WER |
|---|---:|---:|
| uncompressed | 1.56177 | 12.42% |
| full_rank | 1.56177 | 12.42% |
| uniform_b75 | 1.57421 | 12.42% |
| energy_b75 | 1.57421 | 12.42% |
| uniform_b50 | 1.76049 | 13.04% |
| energy_b50 | 1.76049 | 13.04% |
| uniform_b25 | 5.47780 | 86.34% |
| energy_b25 | 5.47780 | 86.34% |
| loss_b75_seed0 | 1.65547 | 13.66% |
| loss_b50_seed0 | 1.69610 | 13.04% |
| loss_b25_seed0 | 5.47780 | 86.34% |
| loss_b75_seed1 | 1.57616 | 11.80% |
| loss_b50_seed1 | 1.61443 | 13.04% |
| loss_b25_seed1 | 5.47780 | 86.34% |
| loss_b75_seed2 | 1.57294 | 11.80% |
| loss_b50_seed2 | 1.61976 | 10.56% |
| loss_b25_seed2 | 5.47780 | 86.34% |

### video-smolvlm2

Completed bounded study.

| Condition | NLL | Teacher KL |
|---|---:|---:|
| uncompressed | 0.72528 | 0.00000 |
| full_rank | 0.72528 | 0.00000 |
| uniform | 7.43225 | 5.94813 |
| energy | 7.55120 | 6.12432 |
| loss_text_only | 2.83802 | 1.74039 |
| loss_video | 2.44631 | 1.32000 |

### reasoning-parent

Completed bounded study.


### reasoning-distill

Completed bounded study.


### math-parent-budget75-ablation

Completed bounded study.

| Condition | NLL | Perplexity |
|---|---:|---:|
| uncompressed | 3.77392 | 43.55050 |
| clip_negative_seed0 | 4.02379 | 55.91268 |
| floor_half_seed0 | 3.97821 | 53.42114 |
| clip_negative_seed1 | 4.31304 | 74.66694 |
| floor_half_seed1 | 3.93077 | 50.94624 |
| clip_negative_seed2 | 5.04652 | 155.48120 |
| floor_half_seed2 | 4.03821 | 56.72458 |

### Imported OPT-1.3B GPU study

Source: results/opt/opt-1p3b. Imported and local execution must remain distinguishable.

| Condition | NLL | Perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|---:|
| full_rank | 2.82150 | 16.80207 | 71.16% | 56.65% |
| uniform_b75 | 2.82990 | 16.94383 | 70.73% | 55.72% |
| energy_b75 | 2.82895 | 16.92776 | 71.00% | 56.52% |
| loss_b75_seed0 | 2.82285 | 16.82481 | 71.16% | 56.27% |
| loss_b50_seed0 | 2.85465 | 17.36841 | 71.55% | 55.68% |
| uniform_b50 | 2.89668 | 18.11386 | 69.59% | 53.32% |
| loss_b75_seed1 | 2.82463 | 16.85468 | 71.16% | 56.82% |
| uncompressed | 2.82156 | 16.80307 | 71.00% | 56.78% |
| loss_b25_seed2 | 3.14701 | 23.26644 | 66.21% | 49.37% |
| loss_b25_seed0 | 3.14674 | 23.26012 | 65.23% | 49.96% |
| loss_b50_seed1 | 2.85588 | 17.38978 | 71.22% | 55.89% |
| loss_b50_seed2 | 2.85583 | 17.38881 | 71.16% | 56.06% |
| energy_b50 | 2.87172 | 17.66738 | 69.64% | 54.04% |
| loss_b25_seed1 | 3.12893 | 22.84959 | 67.08% | 51.43% |
| energy_b25 | 3.16490 | 23.68637 | 66.10% | 48.86% |
| uniform_b25 | 3.37536 | 29.23490 | 61.37% | 45.29% |
| loss_b75_seed2 | 2.82164 | 16.80431 | 71.60% | 56.19% |

### Completed local OPT-125M CPU study

Source: results/opt/opt125-full-cpu. Imported and local execution must remain distinguishable.

| Condition | NLL | Perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|---:|
| full_rank | 3.45823 | 31.76073 | 62.84% | 42.97% |
| uniform_b75 | 3.47675 | 32.35438 | 62.62% | 42.68% |
| energy_b75 | 3.47442 | 32.27914 | 62.68% | 42.97% |
| loss_b75_seed0 | 3.46180 | 31.87424 | 62.68% | 42.93% |
| loss_b50_seed0 | 3.54889 | 34.77486 | 62.73% | 42.63% |
| uniform_b50 | 3.58673 | 36.11578 | 61.75% | 43.10% |
| loss_b75_seed1 | 3.46212 | 31.88452 | 62.84% | 42.97% |
| uncompressed | 3.45823 | 31.76074 | 62.84% | 42.97% |
| loss_b25_seed2 | 4.17791 | 65.22959 | 59.52% | 39.35% |
| loss_b25_seed0 | 4.16008 | 64.07679 | 60.61% | 40.45% |
| loss_b50_seed1 | 3.55290 | 34.91434 | 62.68% | 42.93% |
| loss_b50_seed2 | 3.54012 | 34.47100 | 62.24% | 42.76% |
| energy_b50 | 3.57482 | 35.68826 | 62.19% | 42.89% |
| loss_b25_seed1 | 4.25027 | 70.12434 | 59.74% | 40.82% |
| energy_b25 | 3.98773 | 53.93232 | 60.72% | 39.52% |
| uniform_b25 | 4.04130 | 56.90016 | 60.72% | 38.55% |
| loss_b75_seed2 | 3.46115 | 31.85347 | 62.89% | 42.85% |

### Static deployment and half-storage follow-up

Qwen2.5-Math-1.5B used frozen one-document pilot allocations; seed0 was selected post hoc. Full WT2 evaluation is not full calibration. CPU memory probes and GPU allocator peaks are distinct workloads/accounting measures.

| Condition | Primary unseen WT2 perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|
| native | 20.58492 | 68.66% | 68.69% |
| energy_b50 | 15744.04577 | 52.39% | 28.03% |
| loss_b50_seed0 | 53.69124 | 63.71% | 53.20% |
| half_storage | 20.58477 | 68.66% | 68.64% |

The retained static CPU report measured a modest sub-1% process-memory saving with substantial SVD quality loss; the half-storage comparison preserved measured quality much more closely. Consult the original report for exact workloads and limitations.

Existing pilot/CPU figures (these are not new GPU measurements):

![Allocation quality in the original pilot protocols](../analysis/allocation_quality.png)

![Bounded speech/video diagnostics](../analysis/multimodal_outcomes.png)

![Completed Math CPU quality versus process memory](../analysis/static_quality_memory.png)

## Pending GPU suite: execution ledger

No GPU job is completed merely because it has a launcher or because its CPU counterpart completed.

| Job | Group | Status |
|---|---|---|
| pilot_qwen05 | profiles | complete_audited |
| full_qwen05 | core | complete_audited |
| memory_qwen05 | systems | pending_or_partial |
| pilot_math15 | profiles | complete_audited |
| full_math15 | core | pending_or_partial |
| memory_math15 | systems | pending_or_partial |
| reasoning_math15 | reasoning | pending_or_partial |
| activation_math15 | activation | pending_or_partial |
| pilot_distill15 | profiles | complete_audited |
| full_distill15 | core | pending_or_partial |
| memory_distill15 | systems | pending_or_partial |
| reasoning_distill15 | reasoning | pending_or_partial |
| activation_distill15 | activation | pending_or_partial |
| pilot_qwen15 | profiles | complete_audited |
| full_qwen15 | text_extended | pending_or_partial |
| pilot_qwen3 | profiles | pending_or_partial |
| full_qwen3 | text_extended | pending_or_partial |
| full_llama1 | gated | complete_audited |
| full_llama3 | gated | pending_or_partial |
| opt27 | text_extended | pending_or_partial |
| audio_manifest | multimodal | pending_or_partial |
| audio_multispeaker | multimodal | pending_or_partial |
| video_length_control | multimodal | pending_or_partial |

### GPU: full_qwen05

Source: results/research/gpu/full_qwen05/results.json. Consult the execution ledger before interpreting these outputs as complete.

| Condition | NLL | Perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|---:|
| uncompressed | 2.68451 | 14.65102 | 70.24% | 64.60% |
| half_storage | 2.68451 | 14.65100 | 70.18% | 64.60% |
| full_rank | 2.68451 | 14.65102 | 70.24% | 64.60% |
| uniform_b75 | 6.51233 | 673.39649 | 54.57% | 29.34% |
| energy_b75 | 3.66819 | 39.18078 | 64.91% | 56.14% |
| uniform_b50 | 9.60636 | 14859.00152 | 53.59% | 29.04% |
| energy_b50 | 8.03778 | 3095.71958 | 53.86% | 29.50% |
| uniform_b25 | 8.42492 | 4559.27205 | 53.70% | 26.73% |
| energy_b25 | 8.35304 | 4243.06500 | 54.57% | 26.98% |
| loss_b75_seed0 | 2.89846 | 18.14618 | 66.92% | 58.80% |
| loss_b50_seed0 | 4.14368 | 63.03459 | 61.53% | 47.47% |
| loss_b25_seed0 | 7.16297 | 1290.73928 | 54.95% | 28.62% |
| loss_b75_seed1 | 2.89261 | 18.04037 | 67.14% | 58.75% |
| loss_b50_seed1 | 4.10343 | 60.54755 | 60.99% | 47.35% |
| loss_b25_seed1 | 7.21842 | 1364.33210 | 54.46% | 28.70% |
| loss_b75_seed2 | 2.90556 | 18.27547 | 66.38% | 59.18% |
| loss_b50_seed2 | 4.15970 | 64.05203 | 60.66% | 44.78% |
| loss_b25_seed2 | 7.08731 | 1196.68901 | 54.35% | 27.95% |

### GPU: full_llama1

Source: results/research/gpu/full_llama1/results.json. Consult the execution ledger before interpreting these outputs as complete.

| Condition | NLL | Perplexity | PIQA accuracy | ARC-Easy accuracy |
|---|---:|---:|---:|---:|
| uncompressed | 2.39645 | 10.98416 | 75.14% | 66.29% |
| half_storage | 2.39645 | 10.98417 | 75.14% | 66.29% |
| full_rank | 2.39645 | 10.98416 | 75.14% | 66.29% |
| uniform_b75 | 2.78080 | 16.13195 | 68.61% | 56.94% |
| energy_b75 | 2.63216 | 13.90377 | 70.08% | 59.81% |
| uniform_b50 | 4.76055 | 116.81065 | 54.30% | 35.19% |
| energy_b50 | 4.00011 | 54.60400 | 59.52% | 39.14% |
| uniform_b25 | 6.69508 | 808.41587 | 54.19% | 29.63% |
| energy_b25 | 6.69508 | 808.41587 | 54.19% | 29.63% |
| loss_b75_seed0 | 2.46552 | 11.76959 | 75.35% | 65.82% |
| loss_b50_seed0 | 3.08723 | 21.91634 | 70.08% | 54.59% |
| loss_b25_seed0 | 5.92424 | 373.99579 | 55.11% | 30.13% |
| loss_b75_seed1 | 2.47104 | 11.83470 | 74.97% | 65.74% |
| loss_b50_seed1 | 3.09528 | 22.09342 | 70.46% | 54.59% |
| loss_b25_seed1 | 5.92424 | 373.99579 | 55.11% | 30.13% |
| loss_b75_seed2 | 2.47225 | 11.84910 | 74.86% | 66.04% |
| loss_b50_seed2 | 3.07833 | 21.72217 | 70.02% | 54.55% |
| loss_b25_seed2 | 5.92424 | 373.99579 | 55.11% | 30.13% |

## Interpreting the hypotheses

The completed CPU evidence supports a conditional 50%-budget allocation benefit over energy on the tested text models, with reversals at other budgets. OPT-125M's full 128-document calibration still loses to energy in perplexity at 25%, so more calibration alone did not make the method universally superior. Likelihood improvements did not consistently imply speech recognition or reasoning preservation.

The single-unit additive surrogate had the wrong sign for observed joint calibration damage in the earlier text diagnostics. Nonlinear interactions and calibration noise remain plausible explanations, not experimentally isolated causes. Interpret the activation-second-moment comparator as an in-house basis ablation, not an ASVD/Palu reproduction.

For each new GPU checkpoint, compare every seed/budget against energy, uniform, native and FP16 storage; report reversals and native-quality costs. Compare static peak allocator memory and latency separately. A correct knapsack solution does not validate its additive model or establish practical optimality.

## Remaining agent and human tasks

| Task | Status / dependency |
|---|---|
| external_palu_or_quantized_baseline | implementation_required: A matched published external method has not been reproduced; activation comparator is an in-house variant |
| native_deepseek_mla | adapter_required: Qwen distill is not native MLA; select a pinned checkpoint, profile capacity and implement its joint latent cache separately |
| labeled_video_qa | dataset_and_scorer_required: Fixture teacher KL and repeated-text length control are not human-labeled video-QA accuracy |
| independent_reproduction | independent_person_required: Automated checks and this agent's report are not independent replication |
| human_source_and_submission_review | human_required: Accountable authors must verify sources, interpretation and submission claims |

GPU execution does not grant gated Llama access or implement native MLA. The video fixture is not labeled video-QA; repeated text matches length while changing semantics. The speech follow-up is a speaker-disjoint selected subset, not an official full LibriSpeech result. Missing evidence must remain missing.

## Reproduction and final synthesis

Follow GPU_AGENT_HANDOFF.md. Keep input revisions, source/config hashes, numerical failures, all outcomes, dataset manifests, CUDA environment and actual cache bytes. Before a VM is deleted, archive results and factors and verify the copied archive locally. No claim of independent peer review or submission readiness is implied.

The reporting agent must finish the narrative from these audited artifacts: hypothesis, methods, observations, conditional verdict, competing explanations, limitations and the next discriminating experiment. Check primary sources in research/RELATED_WORK.md and record accountable human review before submission.

Generated at UTC: 2026-11-29T20:03:36.585664+00:00.
