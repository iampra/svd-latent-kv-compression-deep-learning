# Llama validation

Run `python -m pytest tests/llama -q` from the repository root. Tests construct
small local Llama models; no Hub token, pretrained weights or GPU is needed.

Checks cover full-rank native logits parity, nonzero K/V biases, explicit
truncated-weight equivalence, GQA storage shape, exact bytes, causal chunked
prefill/decode, cache reset, left padding, nonzero positions, greedy and beam
generation, cache crop/reorder/repeat, installation rejection and restoration,
and runner isolation between independent sequences.
