# Experiment and task register

> **Status note, November 29, 2026:** this document is a historical snapshot. The current
> results, including the complete Llama-3.2-1B study (Colab L4) and the closed status of
> every unfinished study, are in
> [WHOLE_PROJECT_REPORT.md](../results/research/project-report/WHOLE_PROJECT_REPORT.md) and
> [EXPERIMENT_MATRIX.md](EXPERIMENT_MATRIX.md).

The hypothesis is that measured calibration loss assigns a fixed KV byte budget
more effectively than weight energy. These questions were frozen in PLAN.md;
the exact changes and failed controls are in AMENDMENTS.md. Generated run status
is authoritative at `results/research/analysis/study_status.json`.

All seven declared CPU run directories, including the post hoc allocation
diagnostic, have completed. The retained suite passes 68 tests. The full
benchmark and independent-review tasks below remain separate and unfinished.

| ID | What we meant to learn | What was implemented/measured | How to interpret it |
|---|---|---|---|
| E0 | Exclude a broken computation or unfair byte count | Native/full-rank, cache stepping/reset, byte reconciliation; adapter integration tests | Passing checks supports the tested computations. The initial DeepSeek gate failed and was amended transparently; this is not a compression-quality failure. |
| E1 | Audit existing support before duplicating team work | Fetch main/all branches, merge yash, recompute OPT/Qwen tables and inspect provenance/dtypes | Imported OPT supports loss allocation at benchmark scale; Qwen has a short in-domain protocol and dtype-accounting caveat. Independent GPU replication was not performed. |
| E2 | Compare actual Math parent and reasoning distill at matched bytes | Both FP32, 3 calibration seeds, 1 C4 document/seed, 12 WT2 windows, 128 tokens, 25/50/75% budgets; 50% primary | Read every seed/budget and paired window contrast. Selected token IDs match exactly; model/prompt configurations still prevent an isolated causal distillation claim. Completion is recorded per study. |
| E3 | Check that likelihood is not mistaken for useful reasoning | GSM8K indices 0--3, gold-prefix NLL for 6 conditions, native vs loss-seed0 generation at 128 tokens, index0 additionally at 512 | Explicit-final exact match under a cap is a bounded diagnostic. Show censoring, baseline weakness and every output. No full GSM8K score is claimed. |
| E4 | Test calibration with actual visual input | SmolVLM2: 1 calibration and 3 held-out fixture clips, 2 fixed frames, native teacher-prefix NLL/KL, 50% decoder KV | Completed. Video calibration improves both metrics over text-only on each held-out fixture. Prompt length/content confounding and pseudo-labels prevent causal modality or video-QA conclusions. |
| E5 | Test actual speech and cache ownership | Whisper-tiny: 2 recordings/seed, 8 evaluation recordings; decoder self-KV, transcript NLL, greedy WER, separate cross-KV/features | Completed 17 conditions. Loss NLL improves at 50% for all seeds; WER gains are inconsistent, 75% has reversals, 25% collapses. Only about 1.54% aggregate self-plus-cross KV is saved by 50% self compression. |
| E6 | Decide whether native MLA/larger modalities are feasible and scientifically useful | Model/config/resource audit and a GPU follow-up plan | Resource/design assessment completed; pretrained native-MLA and large audio/video experiments remain deferred. They require different adapters and more resources, not inference from these pilots. |
| E7 | Diagnose the known 75% Math-parent reversal | Post hoc: zero-clip negative unit deltas or forbid ranks below 50%, each at the same 75% total bytes, all 3 seeds | Declared in amendment A6 before ablation outcomes. Compare all six rows with the original loss and energy results; do not replace primary outcomes with a selected favorable ablation. |
| E8 | Turn cache savings into actual process-memory savings and expand held-out quality | Fixed static prefixes, removed K/V weights, direct shared-trunk loading, 18 isolated Windows memory probes; full WikiText-2 evaluation on 3 conditions | Static implementation, pretrained controls and memory measurements complete: median sampled inference RSS is about 0.86% lower at 1024 tokens. Full-corpus quality completed for all 3 conditions (292 windows each); the primary 280-window subset has PPL 20.58 native, 15,744.05 energy50, and 53.69 loss50 seed0. Audit passed. See STATIC_PLAN.md and the separate static-deployment report. |

## Work finished before reporting

* Preserve teammate ownership/history while integrating shared data/evaluation.
* Create a separate research branch, exact-equality allocator and persistent
  rank-switching adapter; retain existing cap-mode callers.
* Pin model/data revisions and sample selection, record environment and actual
  bytes, checkpoint unit sensitivities for resumption.
* Implement local speech and video paths; verify full-rank computation before
  accepting compressed outcomes; retain failures and prospective amendments.
* Generate tables, source-data CSVs, static figures, arithmetic/hash validation,
  literature positioning, methods and a hypothesis-first research narrative.
* Provide a sequential Windows launcher and keep credentials/model caches out
  of git. The full test suite passed 68 tests; see the retained validation log.

Completion records distinguish executed CPU studies from implemented tooling.
The generated status file and final arithmetic/hash audit support this snapshot.

## Remaining research, with the reason it remains

| Task | Why still needed | Dependency and concrete next step |
|---|---|---|
| Full shared protocol on the new parent/distill and a third independently evaluated architecture | CPU pilots use tiny calibration and short contexts | Allocate sustained compute; run the fixed 128-document/1024-token protocol and all held-out/task examples with a profiled peak-memory budget |
| Finish OPT-2.7B and base Qwen loss-aware held-out studies | Existing retained artifacts are partial or in-domain only | Use shared data/evaluator, preserve precision and exact-byte fairness, recover missing per-example evidence |
| Longer/multi-sample reasoning | A 128/512-token greedy cap can censor the behavior of interest | Follow model-appropriate decoding and long generation budgets, preregister task/seed counts, report truncation and exact answer accuracy |
| Larger, length-matched multimodal controls | One visual calibration clip and a single speech speaker do not generalize | Add length-matched text control, more clips/speakers and actual video/audio-QA labels before broadening claims |
| Activation-aware and external compression baselines | Ordinary weight SVD plus three allocation rules is not a state-of-the-art comparison | Reproduce matched Palu/activation-aware/low-bit baselines; see RELATED_WORK.md; separate basis, allocator and kernel effects |
| Native MLA and larger audio models | Current Qwen adapter does not implement native MLA; FP32 weights alone exceed useful local memory | New cache-specific adapter, native baseline and profiled 40/48-GB-class GPU study; no cloud spend was assumed |
| Pretrained Meta Llama | Access later approved; Llama-3.2-1B full GPU study completed on a Colab L4 (Nov 28); 3B blocked by capacity/forecast | See `results/research/gpu/full_llama1/` and the whole-project report |
| Independent reproduction and human source/claim review | Hash checks and AI self-review do not establish scientific validity | Another person reproduces from pinned inputs, verifies every cited source/interpretation and approves any submission |

These are genuine remaining experiments/review dependencies. They are not
reported as achieved by the CPU pilots or hidden behind the word “complete.”
