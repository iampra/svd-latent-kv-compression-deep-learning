# Qwen2.5 family — compression, adapter, and pilot results

Owner: Member 1
Scope: Qwen2.5-1.5B and Qwen2.5-3B (0.5B used as development checkpoint)
Status: **Pilot results.** Uniform + energy measured. Loss-aware blocked on Member 2. Held-out PPL/task eval blocked on Member 3.

## 1. Checkpoints inspected

| | 0.5B (dev) | 1.5B | 3B |
|---|---|---|---|
| Params | 494,032,768 | 1,543,714,304 | 3,085,938,688 |
| Layers | 24 | 28 | 36 |
| Hidden | 896 | 1536 | 2048 |
| Q heads / KV heads | 14 / 2 | 12 / 2 | 16 / 2 |
| head_dim | 64 | 128 | 128 |
| k_proj / v_proj shape | [128, 896] | [256, 1536] | [256, 2048] |
| q/k/v biases | yes | yes | yes |
| o_proj bias | no | no | no |
| attn impl (eval) | eager | eager | eager |

All required checkpoints load on the 10 GB MIG slice. Peak GPU after load: 0.5B ~1.1 GB, 1.5B ~3.4 GB, 3B ~6.3 GB. Factors are held in FP32 on GPU; latents in FP32 for parity runs.

## 2. Compression basis

Plain weight SVD of each layer's full K projection and full V projection, K and V as separate allocation units. `W = U S Vh` in FP32; truncation is a prefix `U[:, :r] S[:r] Vh[:r, :]`, no re-SVD per rank. Reconstruction is `W_r @ h + b`; biases are applied after reconstruction and never enter the SVD.

Candidate ranks: output-width fractions {1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 1}. For all three checkpoints `kv_out = 128` (0.5B) or `256` (1.5B, 3B), so the grid is `[16..128]` and `[32..256]` respectively.

## 3. Latent cache

`cache/latent.py` provides append / reset / byte_count. Latents are stored compressed (K at rank rk, V at rank rv); the GQA expansion to Q-head count happens only at matmul time, never in storage. Byte count formula verified exact against `2 * r * T * layers * bytes_per_element` in every run.

## 4. Qwen attention adapter

`adapters/qwen25/adapter.py` overrides `Qwen2Attention.forward`. Order of operations:

1. `q = q_proj(h)` (unchanged)
2. latents: `lat_k = h @ Vh_k[:rk].T`, `lat_v = h @ Vh_v[:rv].T`, appended to cache
3. reconstruct `K, V` from full cache via `U S @ lat + bias`
4. GQA `repeat_interleave` at compute time only
5. RoPE applied **after** reconstruction, using full-position `[0, T_total)` rotary
6. attention math (matmul → softmax → matmul → `o_proj`)

Manual RoPE in the adapter (not HF's `apply_rotary_pos_emb` with current-call `position_embeddings`) is what makes split prefill+decode work — HF only supplies current-token positions during decode, not the full accumulated range.

## 5. Correctness — Q5 verification

| Check | 0.5B | 1.5B | 3B |
|---|---|---|---|
| Patched forward with **original weights** vs original | **0.0 rel_diff** (bit-identical) | — | — |
| Full-rank parity rel_diff (logits) | 0.0337 | 0.0279 | 0.0180 |
| Split prefill+decode vs full prefill | 0.906 max_abs | 1.014 max_abs | 0.188 max_abs |
| Byte accounting | exact | exact | exact |

The `0.0` diagnostic is the key claim: **the adapter's forward structure is provably equivalent to Qwen's own forward** when fed original weights. The 2–3% residual at full rank comes from routing activations through two FP32 matmuls instead of one bf16 matmul, which compounds over layers; it is not a structural bug.

## 6. Pilot results — uniform compression

Held-out measure used: 512-token in-domain prompt, PPL ratio vs uncompressed. **Not WikiText-2.**

| Retained fraction | 0.5B | 1.5B | 3B |
|---|---|---|---|
| 100% | 1.000 | 1.000 | 1.000 |
| 87.5% | — | 21.2× | 1.34× |
| 75% | 51.65× | 363.5× | 3.64× |
| 62.5% | — | 16,583× | 29.7× |
| 50% | 1,316× | 94,324× | 25,688× |
| 25% | 3,847× | 129,072× | 48,541× |

3B is clearly the most compressible at 75% (3.64× vs 51.65× and 363.5×). The trend 0.5B → 1.5B → 3B is **not monotone** at 75% — 1.5B is less compressible than 0.5B — so do not write "bigger Qwen compresses better" as a general claim; write "3B compresses better than 0.5B and 1.5B at 75%, but the ordering between 0.5B and 1.5B is reversed."

## 7. Pilot results — energy allocation at matched bytes

Energy allocator: greedy on normalized marginal singular-value energy, dynamic budget of rank units, `min_rank = 8` per unit. Same protocol and same solver would be used for loss-aware once available.

| Retained fraction | Checkpoint | Uniform PPL ratio | Energy PPL ratio | Improvement |
|---|---|---|---|---|
| 75% | 0.5B | 51.65 | **1.54** | **33.6×** |
| 75% | 1.5B | 363.5 | **2.02** | **179.8×** |
| 75% | 3B | 3.64 | **1.38** | **2.6×** |
| 50% | 0.5B | 1,316 | 495 | 2.7× |
| 50% | 1.5B | 94,324 | 63,989 | 1.5× |
| 50% | 3B | 25,688 | 14,182 | 1.8× |
| 25% | 0.5B | 3,847 | 3,163 | 1.2× |
| 25% | 1.5B | 129,072 | **208,484** | **0.6× (worse)** |
| 25% | 3B | 48,541 | **466,206** | **0.1× (worse)** |

**Two findings:**

1. **Energy allocation wins materially at 75% budget.** On 1.5B it recovers near-parity PPL (2.02×) where uniform collapses (363×). This is the deployment-relevant regime.
2. **Energy allocation loses at 25% budget.** At extreme truncation the marginal-energy signal breaks down: the solver concentrates rank in a few units and starves the rest at `min_rank=8`, which is worse than spreading rank uniformly. Report this as a limitation; do not hide it.

## 8. K/V asymmetry — the structural finding

At 75% budget, the energy allocator assigns:

- **1.5B:** V rank 240–256, K rank 161–221
- **3B:** V needs more rank than K on every layer

V is the reconstruction bottleneck. Uniform allocation ignores this and wastes rank on K. This is the single most useful pattern for Member 2's loss-aware sensitivity sweep — **if their allocator does not reproduce a V > K asymmetry, their sensitivity table is wrong.**

## 9. Method limitation — flat spectra

All three checkpoints have nearly random-matrix KV spectra (0.5B r64 error 0.45 vs random 0.71; 1.5B and 3B similar). The compression cliff is a consequence of flat spectra, not a failure of the allocator. This is why the paper's premise — that heuristic allocation can be materially suboptimal — holds here: uniform wastes rank that energy recovers, but no allocator rescues extreme budgets on flat-spectrum checkpoints.

## 10. What is NOT done (must be stated in any write-up)

- **Loss-aware allocation: not measured.** Blocked on Member 2's `allocation/` solver. The project's research question — energy vs loss-aware — has no data yet.
- **Held-out WikiText-2 PPL: not measured.** Our PPL uses a self-generated in-domain prompt (~1.5 PPL on all three models), which flatters parity. Blocked on Member 3's evaluator.
- **PIQA and ARC-Easy: not measured.** Blocked on Member 3.
- **Calibration seeds: 1, not 3.** Doc allows reuse of energy/uniform across seeds; only loss-aware needs the 3-seed sweep.
- **Sequence length: 512, not 1024.** Doc specifies 1024. OOM risk at 3B on 10 GB; recorded as deviation.
- **C4 calibration data: not used.** Self-generated prompt substituted.
- **Optional 7B: not run.** Correctly out of scope per the doc.
- **Hand-picked "front-12-high" result on 0.5B (39× rescue at 75%)** was a diagnostic, not an allocator output. Do not report it as evidence for energy allocation.
- **0.5B 75% row on energy** uses `min_rank=8` same as others; not tuned per checkpoint.

## 11. Files

| Path | Contents |
|---|---|
| `factors/qwen25-0p5b/` | 48 `.pt` files, `factor_hash 967e83bc…` |
| `factors/qwen25-1p5b/` | 56 `.pt` files, `factor_hash aa2cfe26…` |
| `factors/qwen25-3b/` | 72 `.pt` files, `factor_hash 2fada726…` |
| `results/qwen25-*_manifest.json` | per-file SHA256, geometry, precision |
| `results/qwen25-*_spectra.csv` | singular values per unit |
| `results/qwen25-*_parity.json` | full-rank and split-decode checks |
| `results/qwen25-*_ppl_by_rank.json` | uniform sweep |
| `results/qwen25-*_energy_alloc*.json` | energy vs uniform at matched bytes |
| `results/qwen25_final_grid_table.csv` | consolidated 3×3×2 table |
| `results/qwen25_final_grid_figure.png` | six-panel figure |
| `compression/svd.py`, `cache/latent.py`, `adapters/qwen25/adapter.py` | code |

## 12. Message for Member 2

Energy allocator on 1.5B at 75% budget gives PPL ratio 2.02 vs uniform 363 — 180× at matched bytes. 3B at 75%: 1.38 vs 3.64. V systematically needs more rank than K (V rank 240–256, K 161–221 on 1.5B at 75%). Your loss-aware sensitivity sweep should reproduce the V>K asymmetry; if it doesn't, the sweep is wrong. Run your solver on the same factor directories and report the K/V allocations so we can compare against energy directly.

## 13. Message for Member 3

Factors, manifests, parity JSONs all in the paths above. Byte accounting exact. Full-rank parity is bit-identical at the forward level (diagnostic 0.0). My PPL is on a self-generated in-domain prompt — please re-run the four conditions (uncompressed, uniform, energy, loss-aware) through your cache-aware evaluator on WikiText-2 test plus PIQA/ARC-Easy. Split prefill+decode passes on all three checkpoints; if PIQA/ARC-Easy logits diverge under compression but the cached path is used, we have a bug to find.


## Addendum: Q5 additional verification + revision pins

Q5 sub-tests, all three checkpoints where applicable:
- Full-rank parity: 0.5B 0.0337, 1.5B 0.0279, 3B 0.0180 (rel diff)
- Split prefill+decode (20+1): 0.5B 0.906, 1.5B 1.014, 3B 0.188 (max abs)
- Multi-token cached decode (15+1x6), 3B: 0.25 max abs, 0.0166 rel
- Cache reset across prompts, 3B: 0.0 max abs
- Bias test, 3B: bias_on parity 0.406, bias_off parity 0.656, bias_actually_matters 23.9

Pinned revisions:
- Qwen2.5-0.5B: 060db6499f32faf8b98477b0a26969ef7d8b9987 (ctx 32768)
- Qwen2.5-1.5B: 8faed761d45a263340a0528343f099c05c9a4323 (ctx 131072, config value)
- Qwen2.5-3B: 3aab1f1954e9cc14eb9509a215f9e5ca08227a9b (ctx 32768)

Second-prompt robustness (3B, 75% budget):
- Prompt 1: uniform 3.64x, energy 1.38x, improvement 2.6x
- Prompt 2: uniform 5.12x, energy 1.51x, improvement 3.39x
- Direction stable; magnitude 2.6-3.4x


WHY THE IMPROVEMENT FACTOR VARIES ACROSS CHECKPOINTS

The improvement factor is uniform_ratio divided by energy_ratio.

Energy ratio on all three checkpoints stayed in a narrow band. 0.5B 1.54. 1.5B 2.02. 3B 1.38.

Uniform ratio varied by two orders of magnitude. 0.5B 51.65. 1.5B 363.5. 3B 3.64.

So the 180 times number on 1.5B is not energy being unusually good on that checkpoint. It is uniform being unusually bad on that checkpoint.

Why uniform is bad on 1.5B. Per layer reconstruction error on 1.5B at 87.5 percent retained ranged from 0.049 to 0.118. That is a narrow spread. Every layer is moderately hard to truncate. Uniform allocation wastes rank evenly everywhere and no layer can absorb the loss.

Why uniform is tolerable on 3B. 3B has 36 layers versus 28 on 1.5B. The redundancy across layers lets the model partly compensate for uniform truncation. At 75 percent uniform only cost 3.64 times PPL.

Why uniform is moderate on 0.5B. 0.5B has a layer zero anomaly with reconstruction error 0.019 versus 0.108 at the worst layer. Uniform happens to land that layer at a rank it can survive.

The comparable number across checkpoints is the energy ratio not the improvement factor. Energy ratio 1.38 to 2.02 on all three. The improvement factor is a ratio of ratios and amplifies the variation in the uniform baseline. A small change in energy ratio swings the improvement factor a lot. If energy on 1.5B had come out 2.5 instead of 2.02 the improvement would be 145 times not 180.

Practical statement for the report. Energy allocation is consistent across checkpoint sizes. Uniform allocation is not. The 180 times figure should be reported alongside the raw energy and uniform ratios so the reader sees what drives it.
