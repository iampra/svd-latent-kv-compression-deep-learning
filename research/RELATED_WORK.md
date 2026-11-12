# Positioning the experiment, without a novelty or superiority claim

Primary sources consulted on 2026-10-25. This is a targeted literature audit,
not an exhaustive systematic review. Machine-read metadata and content still
require human verification before manuscript submission. No external method's
reported numbers are mixed with our experiment tables as if protocols matched.

| Primary source | Relevant idea | Consequence for this project |
|---|---|---|
| [Palu, Chang et al.](https://arxiv.org/html/2407.21118v2) | Low-rank projected KV storage, rank allocation and fused reconstruction kernels | Storing SVD latents and choosing ranks are established ideas. Our eager reconstruction is not their optimized kernel, so their speedups cannot be assigned to our code. A matched Palu reproduction is needed for a competitive-method claim. |
| [ASVD, Yuan et al.](https://arxiv.org/abs/2312.05821) | Activation-aware weight transformation and layer-sensitive calibration, including KV reduction | Calibration-aware decomposition already has precedent. Our loss-aware rank choice keeps an ordinary weight-SVD basis; it does not reproduce activation whitening/scaling. Better rank choice may not repair a poor basis. |
| [SVD-LLM, Wang et al.](https://arxiv.org/abs/2403.07378) | Truncation-aware whitening and layer-wise compensation for weight compression | Weight error and predictive error need not align. It motivates testing activation-aware bases, but weight-compression results are not an interchangeable KV benchmark. |
| [Eigen Attention, Saxena et al.](https://arxiv.org/abs/2408.05646) | Attention evaluated in a reduced-dimensional space | A contrasting route can reduce attention work as well as stored cache. Our reconstruct-before-attention implementation establishes different computational properties. |
| [DynaCalKV, Nguyen and Dang](https://arxiv.org/abs/2607.24331) | Adaptive ranks, head grouping and different K/V treatments; reports caution for GQA | Adaptive rank allocation itself is not a novel claim. MHA/GQA behavior and long context need explicit evaluation; one architecture's favorable result does not establish universality. |
| [OjaKV, Zhu et al.](https://aclanthology.org/2026.findings-acl.494/) | Context-adaptive online subspaces and selected full-rank anchors | Distribution shift can require adapting the basis, rather than just changing a static rank. This is a relevant competitor for the modality/domain-shift hypothesis. |
| [TurboQuant, Zandieh et al.](https://arxiv.org/abs/2504.19874) | Online low-bit vector quantization with distortion guarantees | Low-rank allocation competes with a different way of spending actual bytes. A deployment-quality claim needs matched payload/metadata, native quality, context, and peak-memory comparisons, rather than rank percentages alone. |

Our present contribution is a reproducible within-repository comparison of
allocation objectives, with a specific Math-parent/distill contrast, bounded
speech/video extensions, and an audit of numerical and memory interpretations.
It can reveal failure modes and support a course/research project. It does not
establish a new state of the art or a globally optimal compression system.

A fair next comparison freezes checkpoint/tokenizer/data/context/dtype, reports
all storage including scales, positions and factor overhead, tunes only on
calibration/development data, and evaluates the same held-out samples. Compare
ordinary SVD plus energy/loss ranks, an activation-aware basis with the same
rank solver, a reproducible low-rank external baseline, and a low-bit cache
baseline. Profile kernels separately from quality so algorithmic and systems
effects remain interpretable. This extension is not marked completed here.
