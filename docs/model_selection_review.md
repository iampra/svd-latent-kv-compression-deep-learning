# Branch audit and model selection — 2026-10-25

Historical review before integration. The `yash` work described below was
subsequently merged in `8122fcd` on the research branch. Current implementation,
CPU outcomes and remaining work are in [`research/README.md`](../research/README.md)
and [`research/EXPERIMENTS.md`](../research/EXPERIMENTS.md). The unmerged/dirty
state below describes the time of this audit, not the current checkout.

## Repository state reviewed

`git pull --ff-only origin main` completed: main is already current at
`f8d5bb8be9b2063e55c715dba82b80698f9ce3a1`. Local Member 2 changes were preserved.
`git fetch --all --prune` found `origin/yash`, three commits ahead of main, at
`52e3e5af151d2ff091a54cf6fc89efd912854e2b`. Other fetched remote branch tips
currently point at main. Yash's branch was inspected/tested in an isolated
detached worktree; it has not been merged into this dirty working tree.

The distinction matters: local Member 2 implementation files are not committed
on main yet, and Member 3's substantive work lives on `yash`.

## What exists, and what has actually been measured

| Work | Evidence | Remaining work |
|---|---|---|
| Qwen2.5 0.5B/1.5B/3B on main | SVD/cache/adapter code, spectra, manifests, uniform/energy pilot artifacts | No measured loss-aware comparison or official task evaluation; pilot uses a repeated in-domain 512-token prompt |
| OPT-1.3B on yash | Full-rank control, all three allocation methods, 75/50/25% budgets, three calibration seeds, WikiText-2/PIQA/ARC-Easy metrics | Independent GPU reproduction and shared integration remain |
| OPT-2.7B on yash | Manifest, factors metadata, spectra, verification and partial seed-0 sensitivity CSV | Full sensitivity, allocations and evaluation not committed |
| Shared data/evaluation on yash | Pinned C4 manifests, dev split, WikiText-2/task manifests; cache-aware evaluator and tests | Integrate Member 2 through the CachedLM interface; validate new tokenizer compatibility |
| Member 2 locally | Llama adapter/cache, allocator, runner, preparation helpers and tiny random-model smoke outputs | No pretrained Llama measurements; no authorized Llama access yet |

Validation performed during this review: **37 OPT/evaluator CPU tests passed**
in the isolated yash worktree, and **22 local allocation/Llama tests passed**.
Both used the existing Torch 2.10.0/Transformers 5.1.0 environment. These tests
do not reproduce pretrained GPU measurements. Yash's run manifest reports
Torch 2.11.0+cu128 and Transformers 5.20.2; its requirements instead require
Torch >=2.14.1. Resolve this discrepancy before declaring a reproducible unified
environment or upgrading the current venv.

Primary branch evidence:

- [OPT results and limitations](https://github.com/iampra/svd-latent-kv-compression-deep-learning/blob/52e3e5af151d2ff091a54cf6fc89efd912854e2b/docs/families/opt.md)
- [Shared data protocol](https://github.com/iampra/svd-latent-kv-compression-deep-learning/blob/52e3e5af151d2ff091a54cf6fc89efd912854e2b/data/README.md)
- [Evaluator interface](https://github.com/iampra/svd-latent-kv-compression-deep-learning/blob/52e3e5af151d2ff091a54cf6fc89efd912854e2b/evaluation/README.md)

## Scientific reasons to retain the core families

The research question is whether measured loss sensitivity allocates a fixed
latent-KV byte budget better than singular-value energy or uniform ranks.
Model selection should supply complementary KV geometry, credible uncompressed
task controls, reproducible data and affordable full sweeps.

OPT supplies multi-head attention, wide K/V projections and learned positions.
Qwen supplies grouped-query attention (GQA), narrow K/V projections, RoPE and
projection biases. Yash's OPT results are considerably more tolerant of
truncation than the Qwen pilot, but the different evaluation data prevent a
quantitative cross-family conclusion yet. Completing the same held-out protocol
on Qwen is more valuable than adding another small OPT checkpoint.

For Member 2, use **TinyLlama-1.1B base** as the ungated experimental fallback:
it is an independent pretrained checkpoint with Llama architecture, RoPE and
GQA (32 query heads / 4 KV heads, head dimension 64). It should require less
adapter work than introducing another attention implementation. Compatibility
is an inference from the config, not a completed pretrained parity test.
Report results as TinyLlama; it does not establish results for Meta Llama 3.2.
Keep Llama-3.2-1B/3B as the intended family if approval arrives.

**SmolLM2-135M is a development checkpoint only.** Its small matrices make it
useful for actual pretrained CPU checks, not a replacement for the main study.
Do not interpret SmolLM2 135M/360M/1.7B as a controlled parameter-size sweep:
their configs change from GQA (9/3 and 15/5 heads) to ordinary MHA (32/32).

Use base checkpoints consistently for the initial experiment. Measure native
task accuracy first; weak controls or near-chance task scores can make apparent
compression tolerance uninformative. Compare methods within each checkpoint
at equal actual bytes. Different tokenizers make raw perplexities unsuitable
for direct cross-family ranking; report within-model changes and task effects.

## GPU-aware decision

Local CUDA is currently unavailable. The following are planning recommendations
for batch size 1, 1024-token experiments, not measured memory-fit guarantees:

| Available hardware | Recommended work |
|---|---|
| CPU only | Unit/smoke tests and a bounded pretrained SmolLM2-135M check; prepare shared integration |
| 12–16 GB GPU | Finish the existing Qwen2.5-1.5B/3B loss-aware grid and the independent TinyLlama-1.1B family; preserve OPT results and finish 2.7B |
| 24 GB GPU | Complete the core grid first; Qwen3-4B-Base is the preferred modern extension once its adapter is implemented and verified |
| 48 GB or more | Add Qwen3-8B-Base for a stronger scaling experiment; Qwen2.5-7B is the lower-adapter-effort extension of the existing family |

Qwen3-4B/8B are ungated dense base models with GQA (32 Q / 8 KV heads) and
QK normalization. This adds a scientifically useful architectural test beyond
Qwen2.5. The current adapters omit QK normalization and must not be used on
Qwen3 unchanged. A new forward must normalize reconstructed K before RoPE and
preserve query normalization, followed by pretrained parity and decode checks.

Approximate BF16 weight payload alone is 8.0 GB for Qwen3-4B and 16.4 GB for
Qwen3-8B. SVD factors, reconstructed K/V, logits and attention workspaces add
memory; profile peak allocation before committing to full runs. No default
weight quantization: that would introduce an additional experimental variable.

Yash reports about 6 h 21 m end-to-end for OPT-1.3B on a 12 GB RTX 3080 Ti,
including about 1 h 39 m sensitivity construction per seed. Allocator solving
is negligible compared with calibration inference. GPU access makes the full
study practical but does not make a multi-model sensitivity sweep immediate.

## Integration priorities before another full experiment

1. Integrate yash's shared data manifests and cache-aware evaluator with local
   changes reconciled, and keep its hashes/protocol IDs in every family run.
   Its calibration is 128 fixed documents per seed, rather than our local
   eight-document samples from a 32-document pool. Our 16-window held-out
   preparation is a pilot subset, not the final protocol.
2. Implement the evaluator's reset/step/cache_bytes interface for Member 2 and
   Qwen. Validate tokenized document lengths for each new tokenizer without
   silently replacing examples or regenerating an incomparable data selection.
3. Standardize the solver contract. OPT fixes exactly equal rank/byte totals;
   the local Member 2 solver uses a <= cap and may leave slack. Also reconcile
   historical Qwen free-rank allocations with the common discrete rank grid.
4. Recheck reduced-precision full-rank/decode baselines on real checkpoints.
   The Qwen pilot's 1.8–3.4% full-rank relative logit drift is a measured
   numerical deviation to characterize, not proof of exact end-to-end parity.
5. Finish missing Qwen loss-aware and third-family held-out measurements before
   expanding to larger models. Run additional 7B/8B or longer-context tests as
   explicit extensions. Keep common cross-family context within OPT's limit;
   long-context GQA-only experiments need a separate comparison.

Model/config sources checked anonymously on 2026-10-25 (all ungated):

- [TinyLlama base config](https://huggingface.co/TinyLlama/TinyLlama-1.1B-intermediate-step-1431k-3T/blob/59f6f375b26bde864a6ca194a9a3044570490064/config.json)
- [SmolLM2-135M config](https://huggingface.co/HuggingFaceTB/SmolLM2-135M/blob/93efa2f097d58c2a74874c7e644dbc9b0cee75a2/config.json)
- [SmolLM2-360M config](https://huggingface.co/HuggingFaceTB/SmolLM2-360M/blob/f8027fd0eaeea54caa13c31d31b9fdc459c38b49/config.json)
- [SmolLM2-1.7B config](https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B/blob/effd688a12921b4cc83e3312b6feb579f70f9c71/config.json)
- [Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base)
- [Qwen3-8B-Base](https://huggingface.co/Qwen/Qwen3-8B-Base)
- [Qwen3 architecture report](https://arxiv.org/html/2505.09388v1#S2)
- [Qwen2.5-7B](https://huggingface.co/Qwen/Qwen2.5-7B)
