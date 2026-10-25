"""Inference-only SVD latents for Whisper decoder SELF-attention.

Cross-attention retains its ordinary HF KV cache and is counted separately.
This makes the limited compression scope explicit instead of claiming that
halving self-attention storage halves total ASR memory.
"""

import types
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache, EncoderDecoderCache

from adapters.llama import LlamaLatentCache


def tensor_bytes(cache):
    return sum(t.numel() * t.element_size() for layer in cache.layers
               for t in (layer.keys, layer.values) if t is not None)


class CachedWhisper:
    def __init__(self, model):
        self.model = model
        self.device = next(model.parameters()).device
        self.encoder_hidden = None
        self.compressed = False
        self.reset()

    def reset(self):
        self.cache = EncoderDecoderCache(DynamicCache(), DynamicCache())

    def bind_audio(self, encoder_hidden):
        self.encoder_hidden = encoder_hidden
        self.reset()

    @torch.inference_mode()
    def step(self, ids):
        if self.encoder_hidden is None:
            raise ValueError("Bind an actual encoded recording before decoding")
        out = self.model.model.decoder(input_ids=ids.to(self.device), encoder_hidden_states=self.encoder_hidden,
                                        past_key_values=self.cache, use_cache=True)
        return self.model.proj_out(out.last_hidden_state)

    def parts(self):
        return {"self_attention_bytes": tensor_bytes(self.cache.self_attention_cache),
                "cross_attention_bytes": tensor_bytes(self.cache.cross_attention_cache),
                "encoder_feature_bytes": 0 if self.encoder_hidden is None else self.encoder_hidden.numel() * self.encoder_hidden.element_size()}

    def cache_bytes(self):
        parts = self.parts()
        return parts["self_attention_bytes"] + parts["cross_attention_bytes"]


class WhisperSelfLatentLM(CachedWhisper):
    def __init__(self, model, factors):
        super().__init__(model)
        self.compressed = True
        self.factors = factors
        self.ranks = {i: {u: len(t[1]) for u, t in kv.items()} for i, kv in factors.items()}
        self.originals = []
        for i, layer in enumerate(model.model.decoder.layers):
            attn = layer.self_attn
            self.originals.append(attn.forward)
            prepared = {u: ((U*S).to(self.device), Vh.to(self.device))
                        for u, (U, S, Vh) in factors[i].items()}
            attn.forward = types.MethodType(self._forward(i, prepared), attn)
        self.reset()

    def reset(self):
        if getattr(self, "compressed", False):
            cache = LlamaLatentCache(len(self.ranks))
        else:
            cache = DynamicCache()
        self.cache = EncoderDecoderCache(cache, DynamicCache())

    def set_ranks(self, flat):
        for i, kv in self.ranks.items():
            for u in kv:
                r = flat[f"L{i:02d}_{u}"]
                if type(r) is not int or not 1 <= r <= len(self.factors[i][u][1]):
                    raise ValueError("Invalid Whisper rank")
        self.reset()
        for i, kv in self.ranks.items():
            for u in kv:
                kv[u] = flat[f"L{i:02d}_{u}"]

    def _forward(self, i, factors):
        def forward(attn, hidden_states, key_value_states=None, past_key_values=None,
                    attention_mask=None, cache_position=None, **kwargs):
            if key_value_states is not None:
                raise ValueError("This adapter compresses decoder self-attention only")
            B, T, D = hidden_states.shape
            q = (attn.q_proj(hidden_states) * attn.scaling).view(B, T, attn.num_heads, attn.head_dim).transpose(1, 2)
            rk, rv = self.ranks[i]["k"], self.ranks[i]["v"]
            h = hidden_states.float()
            kl = (h @ factors["k"][1][:rk].T).unsqueeze(1)
            vl = (h @ factors["v"][1][:rv].T).unsqueeze(1)
            if past_key_values is not None:
                cache = past_key_values.self_attention_cache
                positions = cache_position.unsqueeze(0) if cache_position is not None else torch.arange(cache.get_seq_length(i), cache.get_seq_length(i)+T, device=h.device).unsqueeze(0)
                kl, vl = cache.update(kl, vl, i, {"position_ids": positions})
            k = kl.squeeze(1) @ factors["k"][0][:, :rk].T
            v = vl.squeeze(1) @ factors["v"][0][:, :rv].T
            if attn.k_proj.bias is not None:
                k += attn.k_proj.bias
            if attn.v_proj.bias is not None:
                v += attn.v_proj.bias
            total = k.shape[1]
            k = k.view(B, total, attn.num_heads, attn.head_dim).transpose(1, 2)
            v = v.view(B, total, attn.num_heads, attn.head_dim).transpose(1, 2)
            if attention_mask is None and T > 1:
                mask = torch.ones(T, total, device=q.device, dtype=torch.bool).tril(total-T)
            else:
                mask = attention_mask[..., :total] if attention_mask is not None else None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=1.0)
            return attn.out_proj(out.transpose(1, 2).reshape(B, T, D)), None
        return forward

    def close(self):
        for layer, original in zip(self.model.model.decoder.layers, self.originals):
            layer.self_attn.forward = original
        self.reset()
