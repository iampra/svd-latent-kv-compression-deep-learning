# OPT checkpoint comparison

PPL ratio = PPL / uncompressed PPL on WikiText-2.

| Budget | Method | opt-1.3b | opt-2.7b |
|---|---|---|---|
| 75% | uniform | 1.008 | 1.005 |
| 75% | energy | 1.007 | 1.002 |
| 75% | loss-aware | 1.001 | 1.001 |
| 50% | uniform | 1.078 | 1.058 |
| 50% | energy | 1.051 | 1.044 |
| 50% | loss-aware | 1.034 | 1.024 |
| 25% | uniform | 1.740 | 1.431 |
| 25% | energy | 1.410 | 1.327 |
| 25% | loss-aware | 1.376 | 1.631 |
