# Half-storage independent-scoring fallback, October 26

The half-storage pretrained gate stopped before task outcomes. One of eight
control examples had maximum candidate score error 0.0021697646, exceeding the
frozen absolute bound 0.002; all eight decisions agreed. Do not loosen the bound
or reinterpret decision agreement as score equivalence.

Disable shared-prefix branching for HalfStorageLM and evaluate each candidate
independently through the existing continuation_loglik evaluator, with its
original chunking, tokenization and normalization. Native, energy and loss
results already passed their controls and remain unchanged. No half-storage
task examples had been accepted, so there is no mixture of scoring paths in its
task outcomes. The independent path may run slower.

Retain the failed verification byte-for-byte as
results/research/task-followup/half_storage/verification_branched_failed.json.
The replacement verification explicitly records independent_candidates mode.
Agreement with the independent scorer is then guaranteed by using that scorer;
it is not a new proof that branched half-storage evaluation is equivalent.

Different execution shapes can change floating-point results before FP16
rounding; this is a plausible explanation for the larger drift, not a root
cause established by the present diagnostic. Cache dtype/byte and reset tests
remain separate controls. Preserve the original logs and failure state.
