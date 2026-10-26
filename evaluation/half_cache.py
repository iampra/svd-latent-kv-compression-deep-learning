"""CPU control: FP16 persistent KV storage with FP32 attention computation."""
import torch
from transformers.cache_utils import DynamicCache, DynamicLayer

from evaluation.lm import HFCachedLM


class HalfStorageLayer(DynamicLayer):
    def update(self, key_states, value_states, cache_kwargs=None):
        if key_states.dtype != torch.float32 or value_states.dtype != torch.float32:
            raise ValueError("This control requires FP32 attention states")
        keys, values = super().update(key_states.half(), value_states.half(), cache_kwargs)
        return keys.float(), values.float()


class HalfStorageLM(HFCachedLM):
    """Rounds post-RoPE keys and values; includes rounding during prefill.

    Temporary dequantized tensors are not part of persistent cache_bytes().
    This is a CPU FP32 comparator, not an additional saving over native FP16 KV.
    """
    # Pretrained branched-vs-independent scores exceeded the frozen tolerance.
    # Keep the independent evaluation path instead of relaxing that tolerance.
    allow_prefix_branching = False

    def reset(self):
        cfg = self.model.config
        if cfg.model_type not in ("qwen2", "llama") or getattr(cfg, "use_sliding_window", False):
            raise ValueError("Half-storage control supports full-attention Llama/Qwen2 only")
        self.cache = DynamicCache()
        self.cache.layers = [HalfStorageLayer() for _ in range(cfg.num_hidden_layers)]
