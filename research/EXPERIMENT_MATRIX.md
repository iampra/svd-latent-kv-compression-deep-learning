# Experiment map and decision picture

Status checked November 10, 2026; updated November 29 (Llama-3.2-1B complete on Colab L4; experimentation closed). This is a human-readable snapshot, not a
completion marker. Lower perplexity (PPL), NLL, word error rate (WER), and teacher
KL are better; higher task accuracy is better. Compare rows only **within the
same checkpoint and protocol**. A 50% KV budget means half the measured native
cache payload in that study, not half of total GPU or process memory. Three-seed
ranges are outcome ranges, not confidence intervals. Retain the full
[status ledger](../GPU_AGENT_HANDOFF.md) and raw artifacts for final auditing.

## Tested hypotheses and observations

| Study | Status and scale | Main observation | What it establishes and what it does not |
|---|---|---|---|
| Numerical controls and exact-byte allocation | Done; adapter/full-rank, reset, attention, cache and byte checks | Pretrained full-rank gates and actual byte reconciliations passed after recorded amendments | The tested computation is credible; it does not prove every scientific claim. See [methods](METHODS.md) and [amendments](AMENDMENTS.md). |
| OPT-125M CPU | Done; three seeds, 128 C4 documents/seed, 280 WT2 windows, full PIQA/ARC | At 50% KV, native PPL 31.76, energy 35.69, loss 34.47–34.91. At 25%, energy 53.93 beats all loss seeds (64.08–70.12). | Loss wins PPL at 50%/75%, loses at 25%; task accuracy is mixed. [Raw summary](../results/opt/opt125-full-cpu/summary.csv). |
| OPT-1.3B teammate GPU | Done/imported; three seeds, full calibration/tasks | At 50% KV, native PPL 16.80, energy 17.67, loss 17.37–17.39; loss PIQA 71.16–71.55% versus energy 69.64%. | A strong within-model allocation advantage; compressed PPL remains worse than native. Imported, not independently rerun. [Raw summary](../results/opt/opt-1p3b/summary.csv). |
| OPT-2.7B teammate GPU | Done/imported; three seeds, full calibration/tasks | At 50% KV, native PPL 14.33, energy 14.95, loss 14.57–14.72. At 25%, energy 19.01 beats loss 21.21–24.53. | The advantage depends on budget. Imported paired evidence is recovered, not an independent repeat. [Raw summary](../results/opt/opt-2p7b/summary.csv) and [supplement](../results/research/project-report/OPT_SUPPLEMENT.md). |
| Qwen2.5-0.5B RTX 3080 Ti | Done/audited; three seeds, full calibration, 292 WT2 windows and full tasks | At 50% KV, native PPL 14.65, energy 3095.72, loss 60.55–64.05. PIQA native 70.2%, energy 53.9%, loss 60.7–61.5%. | Loss beats energy dramatically across tested budgets/seeds, but native quality is not preserved. [Raw results](../results/research/gpu/full_qwen05/results.json). |
| Math-1.5B CPU loss allocation | Done, **small calibration pilot**; three one-document calibrations | At 50% KV, native NLL 3.77, energy 9.26, loss 4.51–5.09. At 75%, energy beats all loss seeds. | Promising 50% allocation, budget reversal at 75%; cannot substitute for full calibration. [Results](../results/research/analysis/TABLES.md). |
| DeepSeek-R1-Distill-Qwen-1.5B CPU | Done, small calibration pilot; this is Qwen attention, **not native MLA** | At 50% KV, native NLL 4.50, energy 8.91, loss 5.61–5.95. At 75%, loss wins two seeds, loses one. | Loss helps at 50% in the pilot; no native DeepSeek cache conclusion. [Results](../results/research/analysis/TABLES.md). |
| Math-1.5B full held-out/task follow-up | Done, but ranks came from the small CPU pilot and selected seed0 | At 50% KV, native PPL 20.58, energy 15,744.05, loss 53.69; PIQA 68.66/52.39/63.71%, ARC 68.69/28.03/53.20% respectively. | Loss limits damage versus energy while remaining substantially below native quality. [Task report](../results/research/task-followup/REPORT.md). |
| Math static deployment/memory | Done CPU; 18 fresh-process probes | 1024-token median sampled process RSS: native 6683.74 MiB, static loss 6626.55 MiB; 57.19 MiB (0.86%) lower. | A real but small process-memory saving with large quality cost; not a GPU speed/memory result. [Static report](../results/research/static-deployment/REPORT.md). |
| FP16 KV storage control | Done for Math CPU and Qwen GPU | Math PPL 20.58477 versus native FP32 20.58492 while persistent KV payload halves; Qwen GPU quality likewise nearly identical. | A simple precision baseline is strong against FP32 cache; it does not halve a cache already stored in FP16. [Task report](../results/research/task-followup/REPORT.md). |
| Four-question GSM8K probes | Done, tiny and capped | Strict 128-token final-answer accuracy 0/4 for native and compressed; longer single-question outputs differ and can be censored. | No benchmark-scale reasoning accuracy can be inferred. [Snapshot](RESULTS_SNAPSHOT.md). |
| Whisper-tiny speech fixture | Done; 8 evaluation clips, narrow speaker/sample selection | Native WER 12.42%; energy 50% self-KV 13.04%; loss 10.56–13.04% across seeds. 50% self-KV saves about 1.54% of aggregate self-plus-cross KV. | NLL gains do not consistently translate to WER; not an official LibriSpeech benchmark. [Tables](../results/research/analysis/TABLES.md). |
| SmolVLM2 video fixture | Done; 3 held-out clips, 2 frames each | At 50% decoder KV, energy teacher KL 6.124, text-calibrated loss 1.740, video-calibrated loss 1.320. | Video calibration better preserves the native teacher on this fixture; no labeled video-QA accuracy and length/content confounded. [Tables](../results/research/analysis/TABLES.md). |
| Historical base Qwen0.5/1.5/3 pilots | Done as short in-domain pilots | Uniform/energy and dtype accounting inspected; no full held-out loss-aware claim. | Motivation and accounting warning only. [Audit](../results/research/analysis/historical_qwen_dtype_audit.csv). |
| RTX 3080 Ti GPU pilots | Done for Qwen0.5, Math1.5, distill1.5, baseQwen1.5; Qwen3 failed to load | Numerical gates passed on fitting models; FP32 Qwen3 exceeded 12 GB. | Runtime/capacity evidence, not held-out quality. [GPU handoff](../GPU_AGENT_HANDOFF.md). |
| Math-1.5B full GPU | **Partial on friend's host**; native/uniform/energy complete; seed0 sensitivity 412/1,176 trials | No complete loss-aware GPU result yet. | Preserve checkpoints/source receipt; do not count partial rows as a quality conclusion. [GPU handoff](../GPU_AGENT_HANDOFF.md). |
| Calibration batching benchmark (Nov 27) | 1 of 4 cases before GPU guard stop | Resident batch 1/2 at 0.99x legacy speed; batch 2 leaves 0.70 GiB VRAM | Batching rejected; legacy scorer kept. Execution benchmark only. [Session summary](../results/research/throughput/campaign/20261127T202445Z/SUMMARY.md). |
| Llama-3.2-1B Colab L4 | Done/audited; three seeds, full calibration, full WT2/PIQA/ARC, FP32 TF32 off | At 50% KV, native PPL 10.98, energy 54.60, loss 21.72-22.09; PIQA native 75.1%, energy 59.5%, loss 70.0-70.5%. At 75% loss keeps native PIQA (74.9-75.4%). At 25% all three seeds chose identical ranks. | Loss beats energy and uniform at every budget and seed on a third architecture family; native quality preserved only on tasks at 75%. [Results](../results/research/gpu/full_llama1/results.json), [figure](../results/research/throughput/campaign/20261127T202445Z/figures/llama1_quality.png). |
| Llama-3.2-3B | Blocked | FP32 weights exceed 12 GB; on a 24 GB L4 the forecast gate is expected to fail (~44 h calibration) | No result. |

The aggregate verdict is **conditional support** for loss-aware rank allocation (strengthened by the uniformly positive Llama-3.2-1B study),
with clear counterexamples at some budgets. It has **not** shown universal
superiority, native-quality preservation, useful GPU speedups, or state-of-the-art
deployment efficiency. Isolated-unit loss estimates can fail to predict joint
compression; the cause is not isolated by these experiments.

## Pending experiments: what decision each would change

| Priority | Pending run or task | Decision it informs | Current limit |
|---|---|---|---|
| First | Finish full Math-1.5B and distill-1.5B GPU calibration, WT2/PIQA/ARC | Does the pilot allocation advantage survive full protocol? | Math partial; distill not started; not run after the operator closed experimentation (Nov 29) |
| First | GPU memory probes for Qwen0.5, Math, distill | Is compressed KV a practical GPU memory/latency win? | CPU process-memory evidence only |
| Next | Three-draw, 100-question longer Math/distill reasoning | Does a better likelihood allocation preserve actual capped answers? | Four-question probe cannot answer |
| Next | Activation-weighted Math/distill comparison | Does basis quality matter more than allocation rule? | Current bases are ordinary weight SVD |
| Next | Multi-speaker Whisper and video matched-length control | Are narrow speech/video signals robust to sampling and prompt length? | Existing fixtures are small/confounded |
| If time | Base Qwen1.5 held-out full study | Does allocation generalize across Qwen size? | Only pilot done |
| Larger GPU | Base Qwen3 FP32 full study | Does it scale beyond 1.5B under the same precision protocol? | OOM on 12 GB; separate host required |
| External work | Matched Palu/ASVD or low-bit baseline; native MLA; human-labeled video QA | Competitive, architecture-specific and video-understanding claims | Requires new implementations/datasets |
| People/release | Independent reproduction; source/claim review; final report/audit/archive | Credible, traceable submission | Not an automated GPU job |

The [autonomous agent brief](../GPU_OPTIMIZATION_AGENT.md) keeps every item in
its status ledger and continues feasible jobs when one is blocked. The friend's
GPU runs use the [temperature guard](../scripts/gpu_guard.py); a guard trip ends
that attempt and requires inspection before continuing.

## Existing figures

![Allocation quality across tested budgets](../results/research/analysis/allocation_quality.png)

![Math quality versus measured process memory](../results/research/analysis/static_quality_memory.png)

![Speech and video fixture outcomes](../results/research/analysis/multimodal_outcomes.png)

These figures predate the full Qwen0.5 GPU and imported OPT2.7 updates. Read the
table and linked raw artifacts for those results; do not treat the plots as an
up-to-date total-project figure.
