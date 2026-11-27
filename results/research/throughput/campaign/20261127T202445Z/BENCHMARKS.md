# Benchmarks

Execution microbenchmark, not calibration or quality evidence. Hardware: RTX 3080 Ti
(not L40S). Precision: FP32, TF32 off, eager attention, `chunk_size=1024`.

## Attempt A: batch sizes 1, 2 (guard stop)

Command (from `/home/iec/users/yash/personal/kv-gpu-continue`):

```bash
"$KV_GPU_PYTHON" scripts/gpu_guard.py --log $R/guard-bench-a.csv -- \
  "$KV_GPU_PYTHON" -m research.benchmark_calibration \
  --config configs/research/gpu/full_math15.json \
  --factors /home/iec/users/yash/personal/kv-research/factors/research/gpu/full_math15 \
  --documents 8 --repeats 5 --batch-sizes 1 2 --output $R/bench-a-bs1-2
```

| Field | Value |
|---|---|
| Config sha256 | `beef1bb62d81257f...` (`configs/research/gpu/full_math15.json`, unchanged) |
| Factor hash | `a9b38a82a1bb728d...` (original Math factors, matches the partial run) |
| Documents | 8 seed-0 calibration documents x 1024 tokens; 5 timed repeats after an untimed warm-up |
| Numerical gate | Passed (`bench-a-bs1-2/verification.json`) |
| Cases planned / completed | 4 / **1** (`full`); `uniform_half` measured legacy only (median 1.612 s) before the stop |

### Case `full` (all 56 units at full rank 256)

| Candidate | Median s / 8 docs | Repeats (s) | Speedup vs legacy | Max doc NLL error | Peak reserved |
|---|---:|---|---:|---:|---:|
| Legacy scorer | 1.5692 | 1.563-1.578 | 1.000 | 0 | 7.46 GiB |
| Resident inputs, batch 1 | 1.5862 | 1.578-1.590 | **0.989** | 0.0 | 7.46 GiB |
| Resident inputs, batch 2 | 1.5889 | 1.580-1.594 | **0.988** | 2.8e-7 | **10.94 GiB** |

Throughput: ~5,160 tokens/s for every candidate. Figure: [figures/benchmark_full_case.png](figures/benchmark_full_case.png);
data: [figures/benchmark_full_case_source.csv](figures/benchmark_full_case_source.csv).

Gates ([THROUGHPUT_PLAN.md](../../../../../research/THROUGHPUT_PLAN.md)): NLL error <=1e-5 (both pass);
>=10% median speedup in **every** case (both fail on `full`); >=1 GiB below capacity
(batch 2 fails: 12,497,518,592 - 11,741,954,048 B = 0.70 GiB free).

## Not run

Reversed-order repeat (`--batch-sizes 2 1`), sustained loop, PyTorch profile,
prefix-activation reuse, TF32/SDPA amendments: all blocked by the guard stop.
