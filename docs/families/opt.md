# OPT family — compression, adapter, and results

Owner: Member 3
Scope: OPT-1.3B and OPT-2.7B. OPT-125m is the CPU/GPU smoke checkpoint only.
Status: **Both checkpoints complete under the full protocol.** Uniform, energy and loss-aware (3 calibration seeds) measured on held-out WikiText-2, PIQA and ARC-Easy at 75 / 50 / 25 % cache budgets.

Code: `opt/` (pipeline, see `opt/README.md`). Figures and tables: `python -m analysis.opt_report`. Everything below in one view: `opt_results.ipynb`.

## 1. Checkpoints

| | 1.3B | 2.7B |
|---|---|---|
| Params | 1,315,758,080 | 2,651,596,800 |
| Layers | 24 | 32 |
| Hidden `d` | 2048 | 2560 |
| Heads (Q = KV) | 32 | 32 |
| `k_proj` / `v_proj` | [2048, 2048] | [2560, 2560] |
| Allocation units (K + V per layer) | 48 | 64 |
| Rank grid | 256 … 2048 | 320 … 2560 |
| Positions | learned (offset 2), no RoPE | same |
| q/k/v/o biases | yes | yes |
| Revision | `3f5c25d0…` | `905a4b60…` |
| Runtime dtype | FP16 (factors SVD'd in FP32) | FP16 |
| Peak GPU allocated (eval) | 3.7 GB | 7.5 GB |
| Full KV cache @ 1024 tokens | 192 MB | 320 MB |

Hardware: RTX 3080 Ti (12 GB), batch size 1.

## 2. Compression basis and cache

Same basis as Qwen: plain FP32 weight SVD of each layer's full `k_proj` and `v_proj`, K and V as separate allocation units, truncation is a prefix of `U S Vh`, bias added after reconstruction. Rank grid is `d × {1/8 … 1}`.

Differences from Qwen that matter:

- **Multi-head, not GQA.** K/V are full `d × d`, so the "full" cache is much larger per layer and the grid is 8–10× wider than Qwen's 128/256.
- **No RoPE.** Positions enter through the embeddings, so reconstructed K needs no rotation; chunked prefill and decode pass explicit `position_ids` from the cache length.
- **Latents stored in FP16** (the runtime dtype), so cache bytes = tokens × 2 B × Σ ranks. Measured bytes equal nominal bytes in every condition on both checkpoints; no metadata overhead.

## 3. Verification (all pass on both checkpoints)

| Check | 1.3B | 2.7B |
|---|---|---|
| Full-rank NLL, stock vs latent | 2.5480 vs 2.5477 (\|Δ\| 2.6e-4) | 2.4451 vs 2.4452 (\|Δ\| 1.5e-4) |
| Prefill 64 + decode 32: argmax agreement with stock | 0.979 | 1.000 |
| Prefill 64 + decode 32: rel logit diff | 0.0086 | 0.0015 |
| Cache reset across prompts, max \|Δ\| | 0.0 | 0.0 |
| Uniform-50 % measured = nominal bytes | yes | yes |
| Factors restored bit-exactly, no full-history K/V kept | yes | yes |

NLL tolerance is 0.02. On the full evaluation, full-rank latent PPL equals uncompressed PPL to 3 decimals on both checkpoints.

## 4. Results at matched cache bytes

WikiText-2 test, 1024-token windows; PIQA validation (n = 1838); ARC-Easy test (n = 2376). Loss-aware is the mean over 3 calibration seeds, PPL range in brackets. Best per budget in bold.

### OPT-1.3B (uncompressed: PPL 16.80, PIQA 0.710, ARC 0.568)

| Budget | Method | WikiText-2 PPL | PPL ratio | PIQA acc | ARC-Easy acc |
|---|---|---|---|---|---|
| 75 % | uniform | 16.94 | 1.008 | 0.707 | 0.557 |
| 75 % | energy | 16.93 | 1.007 | 0.710 | 0.565 |
| 75 % | loss-aware | **16.83** [16.80, 16.85] | **1.001** | 0.713 | 0.564 |
| 50 % | uniform | 18.11 | 1.078 | 0.696 | 0.533 |
| 50 % | energy | 17.67 | 1.051 | 0.696 | 0.540 |
| 50 % | loss-aware | **17.38** [17.37, 17.39] | **1.034** | **0.713** | **0.559** |
| 25 % | uniform | 29.23 | 1.740 | 0.614 | 0.453 |
| 25 % | energy | 23.69 | 1.410 | 0.661 | 0.489 |
| 25 % | loss-aware | **23.13** [22.85, 23.27] | **1.376** | 0.662 | **0.503** |

### OPT-2.7B (uncompressed: PPL 14.33, PIQA 0.739, ARC 0.603)

| Budget | Method | WikiText-2 PPL | PPL ratio | PIQA acc | ARC-Easy acc |
|---|---|---|---|---|---|
| 75 % | uniform | 14.40 | 1.005 | 0.738 | 0.598 |
| 75 % | energy | 14.35 | 1.002 | 0.741 | 0.597 |
| 75 % | loss-aware | **14.34** [14.33, 14.35] | **1.001** | 0.742 | 0.605 |
| 50 % | uniform | 15.15 | 1.058 | 0.727 | 0.582 |
| 50 % | energy | 14.95 | 1.044 | 0.732 | 0.586 |
| 50 % | loss-aware | **14.67** [14.57, 14.72] | **1.024** | **0.737** | **0.592** |
| 25 % | uniform | 20.51 | 1.431 | 0.638 | 0.418 |
| 25 % | energy | **19.01** | **1.327** | **0.660** | **0.454** |
| 25 % | loss-aware | 23.36 [21.21, 24.53] | 1.631 | 0.597 | 0.375 |

![quality 1.3B](../../results/opt/opt-1p3b/figures/quality.png)
![quality 2.7B](../../results/opt/opt-2p7b/figures/quality.png)
![compare](../../results/opt/figures/compare.png)

**Findings:**

1. **At 75 % and 50 %, loss-aware < energy < uniform on PPL, on both checkpoints, for every seed.** The energy − loss PPL gap at 50 % is 0.28–0.30 (1.3B) and 0.23–0.38 (2.7B).
2. **50 % is where loss-aware pays off on downstream tasks, more clearly on 1.3B.** Over energy at 50 %: 1.3B PIQA +1.5 to +1.9 pp and ARC +1.6 to +2.0 pp; 2.7B PIQA +0.3 to +0.5 pp and ARC +0.4 to +1.2 pp (within noise on 2.7B, see §8).
3. **At 25 %, loss-aware breaks on 2.7B.** It is the worst of the three methods for every seed: PPL ratio 1.48–1.71 vs 1.33 for energy and 1.43 for uniform, with PIQA −3.8 to −7.6 pp and ARC −5.1 to −9.6 pp below energy. On 1.3B it is still (narrowly) the best at 25 %. Cause: §6.
4. **75 % is essentially free on both checkpoints, for every method** (≤ 0.8 % PPL increase even for uniform).
5. **2.7B is more compressible than 1.3B under uniform and energy** (uniform 25 %: PPL ratio 1.43 vs 1.74; energy 25 %: 1.33 vs 1.41). With two checkpoints this is a direction, not a scaling trend.
6. **Energy does not collapse at 25 % on either OPT checkpoint,** unlike Qwen 1.5B/3B, and is the most robust method at that budget.
7. **Seed sensitivity is small at 75 % and 50 %** (PPL range ≤ 0.15) **and large at 25 %** (1.3B 0.42; 2.7B 3.33). On both checkpoints seed 1 is the best seed at 25 %.

## 5. Where the rank goes

![allocation 1.3B](../../results/opt/opt-1p3b/figures/allocation.png)
![allocation 2.7B](../../results/opt/opt-2p7b/figures/allocation.png)

Share of the rank budget given to V (0.50 = even split):

| Budget | 1.3B energy | 1.3B loss-aware | 2.7B energy | 2.7B loss-aware |
|---|---|---|---|---|
| 75 % | 0.54 | 0.59 | 0.57 | 0.61 |
| 50 % | 0.56 | 0.61 | 0.58 | 0.65 |
| 25 % | 0.54 | 0.60 | 0.55 | 0.60 |

- **V needs more rank than K, on both checkpoints — same direction as Qwen.** Both non-uniform allocators shift rank from K to V; loss-aware shifts further than energy, and further on 2.7B than 1.3B.
- **Early-layer K is cheap.** Both allocators starve K in the first ~7 (1.3B) / ~10 (2.7B) layers, down to 1/8 of `d`; single-unit sensitivity there is near zero.
- **A few V units are critical.** 1.3B: V in layers 0 and 2–3. 2.7B: V in layers 0 and 5. Loss-aware keeps these at or near full rank at 75 % and 50 %; energy cannot see them, because their spectra look like every other layer's.
- **Energy and loss-aware disagree on 81–100 % of layers** at the same byte budget, so the quality gaps come from genuinely different allocations.

![sensitivity 1.3B](../../results/opt/opt-1p3b/figures/sensitivity.png)
![sensitivity 2.7B](../../results/opt/opt-2p7b/figures/sensitivity.png)

## 6. Why loss-aware fails at 25 % on 2.7B: the additivity assumption

The loss-aware objective is the **sum of single-unit ΔNLLs**, each measured with every other unit at full rank. That is accurate when few units are truncated hard and breaks down when many are.

At 25 % the allocator pushes many units to the minimum rank (1/8 of `d`), because each one is individually cheap:

| 25 % budget | Units at minimum rank: energy | Units at minimum rank: loss-aware |
|---|---|---|
| 1.3B | 4 / 48 | 19 / 48 |
| 2.7B | 7 / 64 | 26–27 / 64 |

On 2.7B these are mostly V in layers 1–4 and 6–15, plus most early K. Each looks harmless alone in the sensitivity sweep, but truncating them all together is not.

Predicted vs realised NLL increase (predicted = solver objective on calibration data; realised = ln(PPL / uncompressed PPL) on WikiText-2):

| Budget | 1.3B predicted | 1.3B realised | 2.7B predicted | 2.7B realised |
|---|---|---|---|---|
| 75 % | ≈ 0.000 | 0.000–0.003 | ≈ 0.000 | 0.000–0.002 |
| 50 % | 0.011–0.016 | 0.033–0.034 | 0.010 | 0.017–0.027 |
| 25 % | 0.069–0.076 | 0.31–0.33 (~4×) | 0.053–0.055 | 0.39–0.54 (~7–10×) |

The two NLLs are on different data (calibration vs WikiText-2), so the ratios are indicative, not exact. The pattern is clear: the prediction is roughly right at 75 %, off by 2–3× at 50 %, and off by an order of magnitude at 25 % on 2.7B. More units means more interaction terms the objective ignores, which fits 2.7B (64 units) being hit harder than 1.3B (48).

**What to report:** loss-aware allocation from single-unit sensitivity is the best of the three at moderate compression (≥ 50 % retained), but it is not safe at aggressive compression, where energy is more robust. Possible fixes (not run): a per-unit rank floor (e.g. ≥ 1/4 `d`), re-measuring sensitivity around the chosen allocation and re-solving, or blending loss and energy objectives.

## 7. Spectra

![spectra 1.3B](../../results/opt/opt-1p3b/figures/spectra.png)
![spectra 2.7B](../../results/opt/opt-2p7b/figures/spectra.png)

K spectra decay faster than V on both checkpoints (at 25 % rank on 1.3B, K units keep ~75–100 % of energy, V units ~65–75 %). A handful of early K layers are near low-rank, which is why both allocators cut them first. OPT spectra are far from flat, which is consistent with OPT tolerating 50 % uniform truncation where Qwen did not.

## 8. Cost

| | 1.3B | 2.7B |
|---|---|---|
| SVD of all units | 42 s | 78 s |
| Sensitivity sweep, per seed | ~1 h 39 m (336 trials) | ~2 h 57 m (448 trials) |
| Allocation solve (exact DP) | < 0.02 s | < 0.02 s |
| Evaluation, per condition | ~5 min | ~5 min |
| End-to-end run | 6 h 21 m | 10 h 23 m |

Loss-aware construction costs ~140× more than energy (≈ 5,900 s vs 42 s per seed on 1.3B; ≈ 10,600 s vs 78 s on 2.7B). The solver itself is negligible. Sensitivity trial time on 2.7B varied 15–24 s depending on GPU sharing.

## 9. Caveats

- **Two checkpoints.** "2.7B is more compressible" and "loss-aware degrades with size at 25 %" are two-point observations, not trends.
- **Not directly comparable to the Qwen pilot numbers** in `qwen25.md`: those PPL ratios come from a single repeated in-domain 512-token prompt, these from held-out WikiText-2 windows. Directional comparisons (V > K, energy beats uniform at 75 %) are fine; magnitudes are not.
- **Task differences below ~1 pp are noise.** PIQA standard error ≈ 1.1 pp, ARC-Easy ≈ 1.0 pp. This covers all 75 % task differences and the 2.7B 50 % loss-vs-energy task gains. Loss-aware at 50 % slightly exceeding uncompressed on 1.3B PIQA (0.713 vs 0.710) is within noise.
- **Only three budgets.** No finer sweep between 50 % and 25 %, so where loss-aware starts losing to energy on 2.7B is not located. The Qwen-style hand-picked allocations were not run.
- **Calibration and evaluation data differ** (calibration seeds vs WikiText-2 test). Part of the 25 % gap in §6 may be distribution shift, not only non-additivity; the size of the gap (up to 10×) and its growth with unit count point mainly to non-additivity.

## 10. Files

Per checkpoint (`<tag>` = `opt-1p3b`, `opt-2p7b`):

| Path | Contents |
|---|---|
| `results/opt/<tag>/summary.csv` | one row per condition: PPL, PIQA, ARC, bytes, construction time |
| `results/opt/<tag>/tables.md` | generated tables (quality, K/V split, energy vs loss, verification) |
| `results/opt/<tag>/figures/` | `quality.png`, `allocation.png`, `sensitivity.png`, `spectra.png` |
| `results/opt/<tag>/energy_vs_loss.csv` | per-seed allocation disagreement and quality deltas |
| `results/opt/<tag>/metrics/` | per-condition metrics incl. memory breakdown |
| `results/opt/<tag>/allocations/` | per-layer K/V ranks for every condition, incl. solver objective |
| `results/opt/<tag>/sensitivity_seed{0,1,2}.csv` | single-unit sweep |
| `results/opt/<tag>/verification.json`, `manifest.json`, `factors.json`, `spectra.csv` | checks, provenance, factor hash (1.3B `3c8b5a45…`, 2.7B `3f0a6806…`) |
| `results/opt/<tag>/per_example/` | per-window / per-example scores (local only, gitignored) |
| `factors/<tag>/` | factor tensors (local only, gitignored) |

Across checkpoints: `results/opt/compare.md`, `results/opt/figures/compare.png`. Notebook: `opt_results.ipynb`. Generator: `analysis/opt_report.py`.
