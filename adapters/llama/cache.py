"""Dynamic HF cache whose payload is unrotated K/V latents, never expanded GQA."""

import torch
from transformers.cache_utils import DynamicCache, DynamicLayer


class _LatentLayer(DynamicLayer):
    def __init__(self):
        super().__init__()
        self.positions = None

    def update(self, key_states, value_states, cache_kwargs=None):
        positions = cache_kwargs["position_ids"]
        if positions.shape[0] == 1 and key_states.shape[0] != 1:
            positions = positions.expand(key_states.shape[0], -1)
        if self.positions is not None:
            if key_states.shape[0] != self.keys.shape[0]:
                raise ValueError("Cache batch size changed; reset or reorder the cache first")
            if key_states.shape[-1] != self.keys.shape[-1] or value_states.shape[-1] != self.values.shape[-1]:
                raise ValueError("Ranks changed while the cache was populated")
        result = super().update(key_states, value_states, cache_kwargs)
        self.positions = positions.clone() if self.positions is None else torch.cat((self.positions, positions), -1)
        return result

    def reset(self):
        # DynamicLayer.reset zeroes allocated buffers without shrinking their shape.
        # A latent cache reset must also reset the logical sequence length.
        self.keys = self.values = self.positions = None
        self.is_initialized = False

    def reorder_cache(self, beam_idx):
        super().reorder_cache(beam_idx)
        if self.positions is not None:
            self.positions = self.positions.index_select(0, beam_idx.to(self.positions.device))

    def crop(self, max_length):
        length = max_length if max_length >= 0 else max(0, self.get_seq_length() + max_length)
        super().crop(length)
        if self.positions is not None:
            self.positions = self.positions[..., :length]

    def batch_repeat_interleave(self, repeats):
        super().batch_repeat_interleave(repeats)
        if self.positions is not None:
            self.positions = self.positions.repeat_interleave(repeats, dim=0)

    def batch_select_indices(self, indices):
        self.reorder_cache(indices)


class LlamaLatentCache(DynamicCache):
    """HF-compatible cache; K and V each have shape [batch, 1, tokens, rank].

    Position IDs are retained separately so left padding and nonzero positions
    survive decoding. byte_count reports latent payload; metadata is separate.
    """

    def __init__(self, n_layers, dtype=torch.float32):
        super().__init__()
        self.layers = [_LatentLayer() for _ in range(n_layers)]
        self.latent_dtype = dtype

    def byte_count(self):
        return sum(t.numel() * t.element_size() for layer in self.layers
                   for t in (layer.keys, layer.values) if t is not None)

    def metadata_byte_count(self):
        return sum(layer.positions.numel() * layer.positions.element_size()
                   for layer in self.layers if layer.positions is not None)

    def n_tokens(self, layer_idx=0):
        return self.get_seq_length(layer_idx)
