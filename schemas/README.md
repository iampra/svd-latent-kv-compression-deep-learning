# Experiment configuration (Member 2)

`ExperimentConfig` validates immutable model revisions, precision, sequence
length, calibration count, seeds, rank fractions and budget fractions. The
Llama runner loads it from JSON; unexpected fields fail instead of being ignored.
Defaults are 1024 tokens, 8 calibration blocks per seed, seeds 0/1/2 and retained
byte fractions 75%/50%/25%. Rank candidates are output-rank fractions 1/8 through
full rank, following the compression subsystem's eight-step grid.

Inputs to the runner are UTF-8 JSON objects containing `source`, `split` and
`input_ids` (a list of unpadded, fixed-length integer token blocks). Tokenize with
the pinned checkpoint's tokenizer. Supply separate calibration and evaluation
files. Content hashes and split names are copied into the run manifest.

Outputs: `manifest.json` records versions, resolved checkpoint revision, model
geometry, factor hash and input provenance. `parity.json` records tolerances and
measured errors. `sensitivity_seedN.json` records chosen calibration indices and
each unit/rank's measured delta NLL. `metrics.json` records each condition's NLL,
perplexity, ranks, actual cache bytes and byte cap. Factor directories contain
`L00_k.pt`/`L00_v.pt` etc. plus a manifest with per-file SHA-256 hashes.
