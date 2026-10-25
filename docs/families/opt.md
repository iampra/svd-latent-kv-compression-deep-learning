# OPT family — compression, adapter, and results

Owner: Member 3
Scope: OPT-1.3B (done), OPT-2.7B (running). OPT-125m is the CPU/GPU smoke checkpoint only.
Status: **1.3B complete under the full protocol.** Uniform, energy and loss-aware (3 seeds) measured on held-out WikiText-2, PIQA and ARC-Easy at 75 / 50 / 25 % cache budgets. 2.7B in progress.

Code: `opt/` (pipeline, see `opt/README.md`). Figures and tables: `python -m analysis.opt_report`.

## 1. Checkpoints

| | 1.3B | 2.7B |
|---|---|---|
| Params | 1,315,758,080 | — (pending) |
| Layers | 24 | 32 |
| Hidden `d` | 2048 | 2560 |
| Heads (Q = KV) | 32 | 32 |
| `k_proj` / `v_proj` | [2048, 2048] | [2560, 2560] |
| Positions | learned (offset 2), no RoPE | same |
| q/k/v/o biases | yes | yes |
| Revision | `3f5c25d0…` | `905a4b60…` |
| Runtime dtype | FP16 (factors SVD'd in FP32) | FP16 |

Hardware: RTX 3080 Ti (12 GB). Peak allocated during 1.3B evaluation: 3.7 GB.

## 2. Compression basis and cache

Same basis as Qwen: plain FP32 weight SVD of each layer's full `k_proj` and `v_proj`, K and V as separate allocation units (48 units for 1.3B), truncation is a prefix of `U S Vh`, bias added after reconstruction. Rank grid is `d × {1/8 … 1}`, i.e. 256 … 2048 for 1.3B.

Differences from Qwen that matter:

- **Multi-head, not GQA.** K/V are full `d × d`, so the "full" cache is much larger per layer and the grid is 8× wider than Qwen's 128/256.
- **No RoPE.** Positions enter through the embeddings, so reconstructed K needs no rotation; chunked prefill and decode pass explicit `position_ids` from the cache length.
- **Latents stored in FP16** (the runtime dtype), so cache bytes = tokens × 2 B × Σ ranks. Measured bytes equal nominal bytes in every condition; no metadata overhead.

## 3. Verification (all pass)

| Check | 1.3B |
|---|---|
| Full-rank NLL, stock vs latent (WikiText-2 subset) | 2.5480 vs 2.5477 (\|Δ\| 2.6e-4, tol 0.02) |
| Prefill 64 + decode 32 vs stock: argmax agreement | 0.979 |
| Prefill 64 + decode 32 vs stock: rel logit diff | 0.0086 |
| Cache reset across prompts, max \|Δ\| | 0.0 |
| Uniform-50 % measured vs nominal bytes | 100,663,296 = 100,663,296 |
| Factors restored bit-exactly from disk | yes |
| No full-history K/V tensors kept | yes |

Full-rank latent PPL on the full evaluation is 16.802 vs 16.803 uncompressed.

## 4. Results — OPT-1.3B at matched cache bytes

WikiText-2 test, 280 windows × 1024 tokens; PIQA validation (n = 1838); ARC-Easy test (n = 2376). Loss-aware is the mean over 3 calibration seeds, range in brackets.

| Budget | Method | WikiText-2 PPL | PPL / uncompressed | PIQA acc | ARC-Easy acc |
|---|---|---|---|---|---|
| 100 % | uncompressed | 16.80 | 1.000 | 0.710 | 0.568 |
| 75 % | uniform | 16.94 | 1.008 | 0.707 | 0.557 |
| 75 % | energy | 16.93 | 1.007 | 0.710 | 0.565 |
| 75 % | loss-aware | **16.83** [16.80, 16.85] | **1.001** | 0.713 | 0.564 |
| 50 % | uniform | 18.11 | 1.078 | 0.696 | 0.533 |
| 50 % | energy | 17.67 | 1.051 | 0.696 | 0.540 |
| 50 % | loss-aware | **17.38** [17.37, 17.39] | **1.034** | **0.713** | **0.559** |
| 25 % | uniform | 29.23 | 1.740 | 0.614 | 0.453 |
| 25 % | energy | 23.69 | 1.410 | 0.661 | 0.489 |
| 25 % | loss-aware | **23.13** [22.85, 23.27] | **1.376** | 0.662 | **0.503** |

![quality](../../results/opt/opt-1p3b/figures/quality.png)

**Findings:**

1. **Ordering is loss-aware < energy < uniform on PPL at every budget, for every seed.** The energy − loss PPL gap is 0.07–0.12 at 75 %, 0.28–0.30 at 50 %, 0.42–0.84 at 25 %.
2. **50 % is where loss-aware matters most for downstream tasks.** Over energy: PIQA +1.5 to +1.9 pp, ARC-Easy +1.6 to +2.0 pp, consistent across all 3 seeds. Loss-aware at 50 % is within ~1 pp of uncompressed on both tasks; energy and uniform are not.
3. **75 % is essentially free on OPT-1.3B, for every method** (≤ 0.8 % PPL increase even for uniform). Task differences at 75 % are within noise (PIQA standard error ≈ 1.1 pp, ARC ≈ 1.0 pp).
4. **Energy does not collapse at 25 % here,** unlike Qwen 1.5B/3B. It recovers most of the uniform loss (PPL ratio 1.41 vs 1.74); loss-aware improves further, mostly on ARC-Easy.
5. **Seed sensitivity is small** at 75 % and 50 % (PPL range ≤ 0.05) and larger at 25 % (0.42), where seed 1 is clearly better than seeds 0 and 2.

## 5. Where the rank goes

![allocation](../../results/opt/opt-1p3b/figures/allocation.png)

Share of the rank budget given to V (0.50 = even split):

| Budget | uniform | energy | loss-aware |
|---|---|---|---|
| 75 % | 0.50 | 0.54 | 0.59 |
| 50 % | 0.50 | 0.56 | 0.61 |
| 25 % | 0.50 | 0.54 | 0.60 |

- **V needs more rank than K — same direction as Qwen.** Both non-uniform allocators shift rank from K to V; loss-aware shifts further than energy.
- **Early-layer K is cheap.** Both allocators starve K in layers 0–6 (down to 1/8 of `d`); the sensitivity sweep shows almost no NLL change from truncating those units.
- **A few V units are critical.** V in layers 2–3 (and layer 0) is the most sensitive unit in the model; loss-aware keeps V layers 2–3 at full rank at 75 % and 50 %. Energy cannot see this, because those layers' spectra look like every other layer's.
- **Energy and loss-aware disagree on 83–96 % of layers** at the same byte budget, so the PPL and task gaps are from different allocations, not small perturbations of one.

![sensitivity](../../results/opt/opt-1p3b/figures/sensitivity.png)

## 6. Spectra

![spectra](../../results/opt/opt-1p3b/figures/spectra.png)

K spectra decay faster than V (at 25 % rank, K units keep ~75–100 % of energy, V units ~65–75 %). A handful of early K layers are near low-rank, which is why both allocators cut them first. OPT spectra are far from flat, which is consistent with OPT tolerating 50 % uniform truncation where Qwen did not.

## 7. Cost

| | 1.3B |
|---|---|
| SVD of all 48 units | 42 s |
| Sensitivity sweep, per seed (336 single-unit trials on 128 × 1024 calibration tokens) | ~1 h 39 m |
| Allocation solve (exact DP) | < 0.02 s |
| Evaluation, per condition | ~5 min |
| End-to-end run | 6 h 21 m |

Loss-aware construction is ~140× more expensive than energy (≈ 5,920 s vs 42 s per seed); the solver itself is negligible.

## 8. Caveats

- **One checkpoint so far.** Any statement about OPT scaling waits for 2.7B.
- **Not directly comparable to the Qwen pilot numbers** in `qwen25.md`: those PPL ratios come from a single repeated in-domain 512-token prompt, these from 280 held-out WikiText-2 windows. Directional comparisons (V > K, energy beats uniform) are fine; magnitudes are not.
- **Single-unit sensitivity assumes additivity.** The loss-aware objective sums per-unit ΔNLL; interactions between truncated units are not modelled. That it still wins at 25 % suggests the approximation is adequate at these budgets.
- **Only three budgets.** No finer uniform sweep; the Qwen-style hand-picked allocations were not run.
- Loss-aware at 50 % slightly exceeds uncompressed on PIQA (0.713 vs 0.710); this is within noise and should not be reported as an improvement.

## 9. Files

| Path | Contents |
|---|---|
| `results/opt/opt-1p3b/summary.csv` | one row per condition: PPL, PIQA, ARC, bytes, construction time |
| `results/opt/opt-1p3b/tables.md` | all tables above, generated |
| `results/opt/opt-1p3b/figures/` | `quality.png`, `allocation.png`, `sensitivity.png`, `spectra.png` |
| `results/opt/opt-1p3b/energy_vs_loss.csv` | per-seed allocation disagreement and quality deltas |
| `results/opt/opt-1p3b/metrics/`, `per_example/` | per-condition metrics and per-window / per-example scores |
| `results/opt/opt-1p3b/allocations/` | per-layer K/V ranks for every condition |
| `results/opt/opt-1p3b/sensitivity_seed{0,1,2}.csv` | single-unit sweep |
| `results/opt/opt-1p3b/verification.json`, `manifest.json`, `factors.json`, `spectra.csv` | checks, provenance, factor hash `3c8b5a45…` |
| `factors/opt-1p3b/` | 24 factor files (gitignored) |
| `analysis/opt_report.py` | regenerates figures and tables; adds `results/opt/compare.md` once 2.7B finishes |
