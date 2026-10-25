# Llama latent attention

Owner: Member 2. Requires the versions in `requirements-llama.txt`.

`install(model, factors, ranks)` patches an eval-mode, eager Hugging Face
`LlamaForCausalLM`. Factors use Member 1's `{layer: {"k": (U,S,Vh), "v": ...}}`
format; ranks use `{layer: {"k": rk, "v": rv}}`. `uninstall(model)` restores
the exact saved methods. Invalid factors/ranks are rejected before patching.

The adapter stores `h @ Vh[:r].T`, reconstructs `latent @ (U[:,:r]*S[:r]).T`,
adds projection bias, applies Llama's rotary embedding, then performs eager
GQA attention. Only the attention computation expands KV heads. Cached position
IDs preserve left padding and nonzero starting positions. Fixed `llama3` and
default RoPE are supported; dynamic RoPE, static caches, cache offloading,
training and compiled execution are outside this adapter's scope.

`LlamaLatentCache(n_layers, dtype=torch.float32)` implements HF dynamic-cache
sequence lengths, masking, reset, crop, beam reordering and batch selection.
Normal `forward` and greedy/beam `generate` get a fresh latent cache automatically.
For a continued sequence, pass the returned `past_key_values`; for an independent
prompt, omit it or reset it. A populated ordinary HF cache cannot be converted.

`byte_count()` counts only retained K/V latent tensors. `metadata_byte_count()`
counts cached position IDs separately. Temporary reconstructed K/V tensors,
SVD factors, attention workspaces and model weights are not KV payload bytes.
