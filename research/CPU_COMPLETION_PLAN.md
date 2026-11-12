# CPU completion plan, October 26 to November 20

The deadline is November 20; the machine is CPU-only. This amendment is fixed
before the new task or half-storage outcomes. Earlier studies remain intact.

1. Complete all 1,838 PIQA validation and 2,376 ARC-Easy test examples for the
   existing fixed Math-1.5B native, energy50, and loss50 seed0 deployments.
   Use the existing prompts, tokenization split, raw accuracy and character
   normalized accuracy. Seed0 remains an illustrative, post hoc chosen allocation.
2. Add FP16 persistent K/V storage to the FP32 native model as a matched 50%
   cache-payload baseline. Round post-RoPE K/V, dequantize to FP32 for attention.
   Include prefill rounding. Measure actual bytes, full WikiText-2, and both
   complete task sets. Temporary casts and process memory are separate costs.
   This control makes no GPU FP16 memory-saving claim.
3. Validate shared-prefix candidate batching against the independent scorer on
   synthetic Llama and Qwen2, unequal answer lengths, cache reset, and the first
   four pretrained examples of each task before inspecting full accuracies.
   Require absolute candidate score error <=0.002 and identical decisions on
   those controls. Failures stop the optimized scorer; preserve failed evidence.
4. Profile full 128-document calibration on tractable model sizes. Use measured
   CPU throughput to select a queue that fits the deadline, retaining all three
   calibration seeds. Do not call the original 1-document pilots full calibration.
5. Rebuild the evidence register and research narrative when runs finish. Report
   failures, native-quality costs, and negative results. Keep GPU-only, gated
   model, human verification and independent reproduction dependencies explicit.

Hypothesis: allocation by measured loss improves on spectral energy at equal
rank bytes, but might lose to a simpler storage-precision baseline. A favorable
allocation comparison alone does not demonstrate practical compression utility.
Task correctness, language modeling, persistent bytes, process memory and runtime
are separate outcomes. No tuning against the expanded task evaluations is allowed.

The deadline permits long jobs; it is not evidence that every large-model sweep
fits. CPU forecasts and unfinished work will be recorded rather than invented.
