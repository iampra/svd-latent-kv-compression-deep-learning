# Llama 3.2 configurations

`1b.json` and `3b.json` select the base (not Instruct) checkpoints, pinned to
immutable Hub revisions resolved from the official repository metadata on
2026-10-22. Both require authorized access to Meta's gated model repositories:

- https://huggingface.co/meta-llama/Llama-3.2-1B
- https://huggingface.co/meta-llama/Llama-3.2-3B

Model geometry and Llama 3 rotary parameters are loaded from each pinned
checkpoint and recorded in the run manifest, rather than manually approximated.
Defaults: BF16 model and latent payload, FP32 SVD, eager attention, 1024 tokens,
three calibration seeds and byte budgets 75%/50%/25%. For CPU FP32 experiments,
copy a config and set both `dtype` and `latent_dtype` to `float32`; record the
precision change when comparing results.
