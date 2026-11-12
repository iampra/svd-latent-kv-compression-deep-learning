"""The interface the evaluator drives, plus the uncompressed reference implementation.

A CachedLM processes a sequence incrementally: each step(ids) appends ids to the model's
KV storage and returns logits for those positions, attending over everything stored so far.
Compressed family adapters implement the same three methods on top of the latent cache, so
every score passes through the cache that is being measured.
"""
from typing import Protocol

import torch
from transformers import DynamicCache


class CachedLM(Protocol):
    device: torch.device

    def reset(self) -> None:
        """Drop all cached history; the next step starts at position 0."""

    def step(self, input_ids: torch.LongTensor) -> torch.Tensor:
        """input_ids [1, T] -> logits [1, T, vocab]; appends T tokens to the cache."""

    def cache_bytes(self) -> int:
        """Bytes of persistent K/V storage currently held (excludes weights and factors)."""


class HFCachedLM:
    """Uncompressed reference: the stock model with its own DynamicCache."""

    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.reset()

    def reset(self):
        self.cache = DynamicCache()

    @torch.no_grad()
    def step(self, input_ids):
        out = self.model(input_ids=input_ids.to(self.device), past_key_values=self.cache, use_cache=True)
        self.cache = out.past_key_values
        return out.logits

    def cache_bytes(self):
        total = 0
        for layer in getattr(self.cache, "layers", []):
            for t in (getattr(layer, "keys", None), getattr(layer, "values", None)):
                if isinstance(t, torch.Tensor):
                    total += t.numel() * t.element_size()
        return total
