# Shared experiment protocol (Member 2)

1. Pin model revision and runtime versions. Factor each full K/V weight once in
   FP32, using separate units for layer/K and layer/V. Truncate prefixes of that
   SVD; apply bias only after reconstruction. Persist factor hashes.
2. Verify full-rank logits against the native model, whole prefill against
   chunked cached decoding, reset across independent prompts and exact payload
   bytes before reporting any compression result. FP32 parity runs isolate the
   adapter from reduced-precision cache storage. Log actual errors/tolerances.
3. Use disjoint calibration and evaluation data. Default experiment length is
   1024 tokens, with calibration seeds 0, 1, 2. Record source, split, file hashes
   and selected block indices. Use a calibration pool larger than one seed's
   sample count so seeds can draw different subsets. No automatic toy-data
   substitution is allowed for pretrained experiments.
4. Native KV payload is `B*T*sum(K_output_width+V_output_width)*native_element_size`.
   Compressed payload is `B*T*sum(rk+rv)*latent_element_size`; GQA repetition is
   absent from storage. Position metadata, factors and attention workspaces are
   reported separately from KV payload. A payload reduction does not imply the
   same reduction in peak memory or latency.
5. Budgets are fractions of native KV payload. Uniform picks the largest grid
   rank fitting that fraction after dtype-size adjustment. Its actual payload
   becomes the common cap for energy and loss-aware allocation. Record actual
   bytes and slack for every condition. Discrete grids and noisy sensitivity
   curves can leave unused bytes; do not describe such rows as exactly equal
   actual storage. Full rank has the same payload as native only at equal dtype.
6. Compare native, uniform, energy and loss-aware conditions. Energy and loss
   use the same exact knapsack solver/grid. Loss-aware measures single-unit NLL
   deltas relative to full-rank compressed calibration control, then evaluates
   the joint allocation on held-out blocks. Reuse seed-independent uniform and
   energy results; measure loss-aware separately for each calibration seed.
7. Member 3 owns official held-out dataset construction, WikiText-2/task harnesses
   and final analysis. Runner token-block NLL is an integration metric; record
   its actual source and never label synthetic data as a named benchmark.
