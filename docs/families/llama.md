# Llama 3.2 family

Owner: Member 2. Targets: base Llama-3.2-1B and Llama-3.2-3B.

Implementation includes an inference adapter, a Hugging Face dynamic latent
cache, shared uniform/energy/loss-aware allocation, validated experiment
configuration and a reproducible command-line runner. See `runner/README.md`
for setup and commands, and `protocol/README.md` for the comparison contract.

K and V are separate allocation units. Each unit uses the shared compression
subsystem's FP32 weight SVD with prefix truncation. Cached activations stay in
latent rank coordinates; bias and Llama's RoPE are applied after reconstruction.
GQA expansion happens only during attention. Position IDs are kept explicitly,
so decoding supports padding and nonzero positions. Installation preserves the
original methods and restores them on cleanup.

The loss-aware signal is measured calibration delta NLL for one truncated unit
at a time, holding other units full rank. An exact discrete knapsack solver
selects ranks under the same byte cap as the energy signal. The final joint
allocation is evaluated separately, because the additive surrogate does not
capture interactions. V/K asymmetry is a measured outcome, never an imposed rule.

Configs pin official Hub revisions and use 1024-token blocks, three calibration
seeds and 75%/50%/25% byte budgets. Manifests record model geometry, precision,
versions, factor hashes and data provenance. BF16 deployment and FP32 structural
parity runs are recorded separately. The runner accepts actual pretokenized data
from Member 3 without inventing named-benchmark results.

CPU validation uses a tiny random Llama with Llama 3 rotary scaling and GQA.
It exercises native/full-rank parity, explicit truncated-weight equivalence,
whole/chunked decode, reset, padding/positions, exact cache bytes and generation.
The smoke artifact also runs all methods, budgets and calibration seeds.

Measured CPU verification (Torch 2.10.0, Transformers 5.1.0): all 15 allocation,
adapter and runner tests passed. The random tiny Llama smoke run's full-rank
maximum absolute logit error was `1.6391e-7`, relative L2 error `3.4903e-7`,
chunked-decoding maximum error `5.9605e-8`, and reset error `0`. Full-rank payload
was exactly 8192 bytes for batch 2, 16 tokens, two layers and K/V rank 16 in FP32.
All 16 experiment rows (native plus uniform/energy and three loss-aware seeds
at each budget) completed, with every allocation inside its cap. See
`results/llama/smoke/smoke_report.json` and `results/llama/completion_status.json`.

For the subsequent shared-evaluator integration and ungated pretrained CPU
studies, see [`research/README.md`](../../research/README.md). The 15-test count
above is the original smoke snapshot. The integrated study passed 68 tests;
the subsequent static-deployment extension passes 74, recorded separately under
`results/research/static-deployment/test_validation.json`.

**Pretrained Meta-Llama experiments remain pending.** This checkout has no Llama 1B/3B
weights, CUDA device or supplied calibration/evaluation corpus. No pretrained
perplexity, task accuracy or family-comparison conclusion is claimed. Running
on CPU is supported, but full checkpoints and repeated sensitivity sweeps can
be slow. Authorized model access and data are required on either CPU or GPU.

Official checkpoint sources:

- https://huggingface.co/meta-llama/Llama-3.2-1B
- https://huggingface.co/meta-llama/Llama-3.2-3B

Member 1 can use `allocation.sensitivity.measure_sensitivity` and
`allocation.allocate` with the Qwen evaluator callback and original SVD grid.
Member 3 can use the adapter with explicit `LlamaLatentCache` objects in the
benchmark harness, resetting between independent prompts. Position metadata,
factor residency and reconstruction workspaces must be distinguished from
KV payload when reporting memory.
