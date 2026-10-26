# opt — OPT KV-cache compression experiments

Owner: Member 3. A self-contained pipeline for `facebook/opt-1.3b` and `facebook/opt-2.7b`. The only shared pieces are the fixed data (`data/`) and the evaluator (`evaluation/`), so OPT results are measured the same way as the other families.

| File | What it does |
|---|---|
| `svd.py` | FP32 SVD of each layer's full `k_proj` / `v_proj`; rank grid d × {1/8 … 1}; spectra; factor hash |
| `cache.py` | latent cache: per layer, only `[T, r]` K and V latents in the runtime dtype |
| `attention.py` | drop-in OPT attention: latents in, K/V reconstructed (+ bias) on use, own causal mask |
| `lm.py` | `OPTLatentLM`: installs or uninstalls the attention, feeds explicit `position_ids`, implements the evaluator interface |
| `allocation.py` | exact DP budget solver (equality on rank sum) + energy / loss-aware / uniform objectives |
| `sensitivity.py` | single-unit rank sweep on calibration data (resumable CSV) |
| `run.py` | per-model protocol steps 1–8 |

## OPT specifics

- **Multi-head attention:** `k_proj` and `v_proj` are full `d × d` matrices (2048 for 1.3B, 2560 for 2.7B), so the rank grid runs from d/8 to d.
- **Positions:** OPT has no RoPE. Learned position embeddings (index + 2) are added to the input, so reconstructed K needs no rotation. During chunked prefill and decode the absolute positions come from the cache length, passed as `position_ids`.
- **Biases:** `k_proj` and `v_proj` have biases, added after reconstruction. Q is pre-scaled by `head_dim^-0.5` as in HF.
- **Precision:** factors are computed in FP32 and cast to the runtime dtype (FP16 for the real runs). Latents are stored in the runtime dtype, so cache bytes = tokens × 2 bytes × Σ ranks.

## Running

```bash
python -m opt.run --config configs/opt/opt-125m-smoke.json          # CPU smoke test, minutes
python -m opt.run --config configs/opt/opt-1p3b.json --device cuda  # required run
python -m opt.run --config configs/opt/opt-2p7b.json --device cuda
python -m opt.run --config configs/opt/opt-1p3b.json --stages sensitivity   # a single stage
```

Stages run in order: `manifest` → `factors` → `verify` → `sensitivity` → `allocate` → `evaluate` → `summary`. Each stage reuses finished outputs, so an interrupted run resumes. `verify` stops the run if any check fails.

**Cost (1.3B):** 48 units × 7 reduced ranks = 336 sensitivity trials per seed, each over 128 × 1024 calibration tokens. Evaluation covers 17 conditions: uncompressed, full rank, uniform and energy at 3 budgets, and loss-aware at 3 budgets × 3 seeds. Each condition runs 280 WikiText-2 windows, 1838 PIQA and 2376 ARC-Easy examples.

## Outputs (`results/opt/<tag>/`)

Memory interpretation: the persistent adapter retains full up/down bases when
ranks change. The legacy `factor_bytes` field is the **nominal prefix-trimmed**
factor size. New evaluations also report `prepared_basis_bytes` from actual
retained tensors. Original imported metrics are preserved; their CUDA peak
measurements include the resident allocation and do not demonstrate lower peak
memory simply because cache payload shrinks. See the research memory audit.

`manifest.json`, `factors.json`, `spectra.csv`, `verification.json`, `sensitivity_seed{s}.csv`, `allocations/<condition>.json`, `metrics/<condition>.json`, `per_example/<condition>.jsonl`, `summary.csv`, `energy_vs_loss.csv`. Factor tensors go to `factors/<tag>/`, which is gitignored; `factors.json` records their hash.
