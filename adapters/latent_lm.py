"""One persistent prefix-SVD adapter implementing the shared CachedLM interface."""

import torch
from torch import nn

from adapters.llama import LlamaLatentCache, install, uninstall
from protocol import ranks_from_units, unit_id


class DecoderView(nn.Module):
    """Expose a multimodal model's language decoder without its vision encoder.

    This view shares the original modules/weights. Prepared visual embeddings
    remain explicit, separately accounted inputs; they are never called KV cache.
    """
    def __init__(self, decoder, lm_head):
        super().__init__()
        self.model = decoder
        self.lm_head = lm_head
        self.config = decoder.config

    def forward(self, input_ids=None, inputs_embeds=None, past_key_values=None, use_cache=True, **kwargs):
        output = self.model(input_ids=input_ids, inputs_embeds=inputs_embeds,
                            past_key_values=past_key_values, use_cache=use_cache, **kwargs)
        return type("DecoderOutput", (), {"logits": self.lm_head(output.last_hidden_state),
                                         "past_key_values": output.past_key_values})()


class LatentLM:
    """Llama/Qwen2 CachedLM; rank changes reset every cache before reuse."""
    def __init__(self, model, factors, latent_dtype=torch.float32):
        self.model = model
        self.device = next(model.parameters()).device
        self.factors = factors
        self.ranks = {i: {u: len(t[1]) for u, t in kv.items()} for i, kv in factors.items()}
        self.max_ranks = {i: dict(kv) for i, kv in self.ranks.items()}
        self.cache = LlamaLatentCache(len(self.ranks), latent_dtype)
        self.closed = False
        install(model, factors, self.ranks)

    def reset(self):
        self.cache.reset()

    def set_ranks(self, ranks):
        if self.closed:
            raise RuntimeError("Adapter is closed")
        if ranks and isinstance(next(iter(ranks)), str) and next(iter(ranks)).startswith("L"):
            ranks = ranks_from_units(ranks)
        if set(ranks) != set(self.max_ranks):
            raise ValueError("Rank map must cover every layer")
        for i, kv in ranks.items():
            if set(kv) != {"k", "v"} or any(type(r) is not int or not 1 <= r <= self.max_ranks[i][u] for u, r in kv.items()):
                raise ValueError("Rank map contains invalid ranks")
        self.reset()
        for i, kv in ranks.items():
            self.ranks[i].update(kv)

    @torch.inference_mode()
    def step(self, input_ids):
        return self.model(input_ids=input_ids.to(self.device), past_key_values=self.cache, use_cache=True).logits

    @torch.inference_mode()
    def step_embeds(self, embeddings):
        return self.model(inputs_embeds=embeddings.to(self.device), past_key_values=self.cache, use_cache=True).logits

    def cache_bytes(self):
        return self.cache.byte_count()

    def close(self):
        if not self.closed:
            uninstall(self.model)
            self.reset()
            self.closed = True

    def flat_ranks(self):
        return {unit_id(i, u): r for i, kv in self.ranks.items() for u, r in kv.items()}
