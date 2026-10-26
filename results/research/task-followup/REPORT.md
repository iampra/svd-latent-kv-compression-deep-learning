# Full downstream task follow-up

Working research draft; human verification and independent reproduction remain pending.

The hypothesis was that measured-loss allocation beats spectral allocation at equal KV bytes. The half-storage control asks whether that advantage survives a simpler precision baseline.

| Condition | PIQA completed | PIQA acc | ARC-Easy completed | ARC-Easy acc |
|---|---:|---:|---:|---:|
| native | 1838/1838 | 68.66% | 2376/2376 | 68.69% |
| energy_b50 | 1838/1838 | 52.39% | 2376/2376 | 28.03% |
| loss_b50_seed0 | 1838/1838 | 63.71% | 2376/2376 | 53.20% |
| half_storage | 0/1838 | pending | 0/2376 | pending |

Only complete aligned task sets support final comparisons. Partial accuracies are progress indicators and may reflect example ordering.

The SVD allocations were frozen from the earlier one-document Math pilot; the selected loss seed was post hoc. Full task evaluation does not convert its calibration into the 128-document protocol. CPU FP32 storage baselines do not establish GPU gains.

See summary.json for character-normalized accuracy and conditional paired accuracy differences. Earlier full WikiText results showed a substantial native-quality cost despite a better result than spectral energy. Each downstream result must be interpreted separately.

## Full WikiText-2 comparison

| Condition | Unseen-window perplexity |
|---|---:|
| native | 20.58492 |
| energy_b50 | 15744.04577 |
| loss_b50_seed0 | 53.69124 |
| half_storage | pending |

## Full calibration studies

These studies test the allocation hypothesis with 128 documents per seed on smaller checkpoints. Their model sizes and precisions differ from the Math deployment study, so compare methods within each study.

### OPT-125M

Full run pending or interrupted; no completion claim.


### Qwen2.5-0.5B

Full run pending or interrupted; no completion claim.


The mechanism remains a hypothesis: single-unit calibration damage is additive in the optimizer, while attention and residual streams interact when units are compressed together. Earlier measured joint calibration residuals support that limitation. More calibration can reduce sampling noise; it cannot make the additive model exact.

A successful comparison against energy supports the allocation method only at that model, budget and sample. If half-storage preserves quality better, SVD has not established the best practical CPU tradeoff. If downstream accuracy changes differently from perplexity, the metrics measure different behavior; do not select whichever metric favors the hypothesis.

GPU scalability, native-MLA integration, large labeled audio/video benchmarks, gated Llama access, independent replication and human verification remain separate dependencies. This automated report does not mark those completed.
