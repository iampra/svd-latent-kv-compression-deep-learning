# Llama result status

This folder retains the original Meta-Llama smoke snapshot. The integrated
original repository suite passed 68 tests; see `../research/test_validation.json`.
The later static-deployment extension passes 74 tests, recorded separately in
`../research/static-deployment/test_validation.json`.
Ungated pretrained text/speech/video studies and current pending tasks are
documented in `../../research/README.md`. They are not Meta-Llama results.
The latest Meta-Llama access check still returns HTTP 403.

`smoke/` contains measured CPU integration results for a randomly initialized
tiny Llama. These verify implementation behavior and exercise the allocation
pipeline. They are **not pretrained Llama 3.2 quality measurements**.

All 15 CPU tests passed. The smoke run's full-rank maximum absolute logit error
was `1.6391e-7`; chunked-decoding error was `5.9605e-8`; reset error was zero.
All allocation payloads fit the common byte cap. See `completion_status.json`
for implementation status and `smoke/smoke_report.json` for measured checks.

Official 1B/3B checkpoint experiments have not been run in this checkout. The
local environment has no CUDA GPU or cached Llama checkpoint. Full experiments
also need authorized access to Meta's gated weights and actual tokenized
calibration/evaluation data. See `runner/README.md` for commands.

Do not mix smoke metrics into family comparisons or claim WikiText-2, PIQA,
ARC-Easy or C4 results from these files. Put each real run in a separate empty
directory and keep its config, manifest, factor hashes, parity, sensitivities
and metrics together.
