# What is actually optimized and measured

For projection unit `u = (layer, K or V)`, write its ordinary weight SVD as
`W_u = U_u diag(s_u) V_u^T`. At prefix rank `r_u`, the cache stores
`z_u = h V_u[:, :r_u]`, and reconstructs
`z_u diag(s_u[:r_u]) U_u[:, :r_u]^T + bias`. Llama/Qwen keys receive the
original positional rotation **after** reconstruction. The adapter preserves
the query path and attention conventions. Qwen3 Q/K normalization and native
MLA need different verified paths; neither is silently covered by this adapter.

The cost at batch `B`, cached length `T` and latent element width `b` is
`B*T*b*sum_u(r_u)`. Per-position metadata, factor tensors, original weights,
attention workspaces, visual/audio encoder features and any uncompressed
cross-attention cache are different costs. The CPU pilots use FP32 native and
latent payloads (`b=4`); historical OPT uses FP16 (`b=2`). Historical Qwen's
BF16-native/FP32-latent discrepancy is reported separately.

The two optimization objectives use the same candidate grid and exact cost:

* Energy damage: `e_u(r) = sum_{j>r}(s_uj^2) / sum_j(s_uj^2)`.
  This is **normalized separately per unit**, not an unnormalized global
  Frobenius error or an activation-aware covariance objective.
* Loss damage: `d_u(r) = L_cal(model with only u at r) - L_cal(full-rank model)`.
  Negative observations are retained. No monotonicity or diminishing returns
  are imposed, and held-out quality never selects an allocation.

The dynamic program minimizes the sum of those unit damages with
`sum_u(b*r_u) = target_bytes_per_token`. The equality mode keeps states that
would be dominated under a less-than-or-equal cap: spending extra bytes may be
mandatory. The solver is globally exact **for the supplied additive objective
and finite grid**, up to ordinary floating-point comparisons. It does not
optimize the true joint neural-network loss directly.

Uniform allocation chooses the same retained fraction of each unit's full rank.
For the CPU text/audio grid `{.25,.5,.75,1}`, the 25% total budget has only one
feasible allocation. All methods therefore agree there by construction. Video
uses `{.25,.5,1}` at 50%. The imported OPT and historical Qwen grids differ and
are not pooled as identical protocols.

## Why energy and loss can disagree

Ordinary truncated SVD controls weight reconstruction error. For hidden-state
second moment `C_h`, the expected squared projection-output error depends on
`trace(DeltaW * C_h * DeltaW^T)`, not only on `||DeltaW||_F^2`.
An isotropic `C_h` would make these proportional within a projection; real
activations and downstream loss curvature add further structure. Unit-wise
energy normalization also changes how scales compete across projections.
This motivates calibration but does not prove that any particular noisy
calibration sample estimates held-out importance accurately.

Joint loss can be written schematically as a sum of single-unit effects plus
interaction and higher-order terms. Our diagnostic measures the difference
between the observed jointly compressed calibration delta and the sum used by
the solver. A large residual rejects the additive prediction on that sample;
it does not uniquely identify which pair of layers caused it. Seed shifts,
domain mismatch, rank granularity and native numerical differences remain
alternative or additional explanations for held-out behavior.

`energy_loss_correlations.csv` compares energy and measured unit loss **within
each fixed rank fraction**, with K/V strata. Pooling fractions could produce a
trivial correlation because stronger compression tends to increase both.
Layers are dependent, and these descriptive correlations have no inferential
p-values or causal interpretation.

## Outcome units and aggregation

Text NLL sums next-token negative log likelihood over 127 targets in each of
12 independent 128-token cache-reset windows. PPL is `exp(mean NLL)`.
The paired loss-minus-energy bootstrap resamples aligned windows, not tokens
or calibration seeds. It describes the selected corpus subset; dependence
and limited sample selection prevent a population significance claim.

Speech NLL is token-weighted over all teacher-forced transcript tokens. WER
is total word edit distance divided by total reference words, with the
normalization and generation cap recorded in the manifest. It is not the mean
of per-utterance WER. Different utterance lengths imply that equal self-cache
retention percentages do not imply identical absolute bytes between utterances.
Every allocation is compared on the same utterance. The fixture's eight
evaluation recordings are not eight independent speakers.

Video NLL and KL are macro-averaged across three clips. KL is averaged across
the native teacher's caption positions using its full vocabulary distribution.
Tiny negative floating-point KL values are recorded raw and clamped at zero
for the reported aggregate. Both outcomes are shown; the prospective plan did
not designate one confirmatory primary endpoint. Captions are capped native
pseudo-labels, not natural annotations. All methods use the same prepared
embeddings and teacher targets. Text-only calibration also removes visual
tokens and changes prompt length, a confound for a causal modality claim.

Reasoning likelihood averages the four per-question gold-target mean NLLs.
Targets are capped at 128 tokens and their original length/censoring is saved;
this can be only a derivation prefix, not complete-answer likelihood. Native
and seed-0 loss allocations additionally receive bounded greedy generation.
Only explicit completed numeric finals are parsed; capped generations count
as incorrect under that cap and are reported as censored. Greedy short-cap
generation is a controlled resource diagnostic. DeepSeek's model card recommends
sampling and much longer outputs for its own evaluation, so this is not a
reproduction of its reported reasoning scores or a general assessment of the
model's reasoning ability.
