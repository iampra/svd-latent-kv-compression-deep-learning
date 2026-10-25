"""Llama 3.2 attention adapter using Member 1's prefix SVD factor format."""

import types

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb, eager_attention_forward

from .cache import LlamaLatentCache


def _unit(mapping, layer, kind):
    return mapping[layer if layer in mapping else str(layer)][kind]


def install(model, factors, ranks, cache=None):
    """Patch an eval-mode LlamaForCausalLM in place; return the model.

    factors[layer]['k'/'v'] = (U, S, Vh), ranks[layer]['k'/'v'] = int.
    Fresh HF caches are replaced automatically, including during generate().
    Populated ordinary HF caches cannot be converted to latent coordinates.
    Call uninstall before changing factors/ranks. Only eager inference is supported.
    """
    if hasattr(model, "_llama_latent_state"):
        raise ValueError("Adapter already installed; uninstall it before changing ranks")
    if model.training:
        raise ValueError("Call model.eval() before installing the inference adapter")
    if model.config.model_type not in {"llama", "qwen2"}:
        raise ValueError("Expected a Llama or Qwen2 model with unnormalized Q/K projections")
    if model.config._attn_implementation != "eager":
        raise ValueError("Load with attn_implementation='eager' to preserve causal masking")
    layers = model.model.layers
    if cache is not None and (not isinstance(cache, LlamaLatentCache) or len(cache.layers) != len(layers)):
        raise ValueError("cache must be a LlamaLatentCache with one entry per layer")
    if cache is not None and cache.get_seq_length():
        raise ValueError("Installation requires an empty cache")
    rotary = model.model.rotary_emb
    rope_type = getattr(rotary, "rope_type", "default")
    if rope_type not in {"default", "llama3"}:
        raise ValueError("Only fixed default/llama3 RoPE is supported")

    # Validate and prepare every layer before changing any forward method.
    prepared = []
    for i, layer in enumerate(layers):
        attn = layer.self_attn
        unit_factors = {}
        for kind in ("k", "v"):
            U, S, Vh = _unit(factors, i, kind)
            r = _unit(ranks, i, kind)
            proj = getattr(attn, kind + "_proj")
            if type(r) is not int or not 1 <= r <= len(S):
                raise ValueError(f"Invalid rank for layer {i} {kind}: {r}")
            if U.ndim != 2 or S.ndim != 1 or Vh.ndim != 2 or U.shape != (proj.out_features, len(S)) or Vh.shape != (len(S), proj.in_features):
                raise ValueError(f"Factor geometry mismatch at layer {i} {kind}")
            if not all(torch.isfinite(t).all() for t in (U, S, Vh)):
                raise ValueError(f"Nonfinite factors at layer {i} {kind}")
            # Keep the full basis once so a sensitivity sweep can update prefix
            # ranks without repeatedly transferring/factorizing every layer.
            left = (U * S).detach().to(proj.weight.device, torch.float32)
            right = Vh.detach().to(proj.weight.device, torch.float32)
            unit_factors[kind] = (left, right)
        prepared.append(unit_factors)

    originals = [layer.self_attn.forward for layer in layers]
    for i, layer in enumerate(layers):
        layer.self_attn.forward = types.MethodType(_forward(i, prepared[i], rotary, ranks), layer.self_attn)

    def prepare_cache(module, args, kwargs):
        use_cache = kwargs.get("use_cache", model.config.use_cache)
        if use_cache is None:
            use_cache = model.config.use_cache
        past = kwargs.get("past_key_values")
        if past is not None or use_cache:
            if past is None or (isinstance(past, DynamicCache) and not isinstance(past, LlamaLatentCache) and past.get_seq_length() == 0):
                kwargs["past_key_values"] = cache if cache is not None else LlamaLatentCache(len(layers))
            elif not isinstance(past, LlamaLatentCache):
                raise ValueError("Pass a LlamaLatentCache, not a populated ordinary/static cache")
        return args, kwargs

    hook = model.model.register_forward_pre_hook(prepare_cache, with_kwargs=True)
    model._llama_latent_state = (originals, hook)
    return model


def _forward(layer_idx, factors, rotary, ranks):
    def forward(attn, hidden_states, position_embeddings=None, attention_mask=None,
                past_key_values=None, cache_position=None, position_ids=None, **kwargs):
        if attn.training:
            raise RuntimeError("Latent attention supports inference only")
        # Older supported HF forwards use the singular spelling.
        past = kwargs.pop("past_key_value", past_key_values)
        B, T, _ = hidden_states.shape
        hd = attn.head_dim
        n_kv = attn.config.num_key_value_heads
        q = attn.q_proj(hidden_states).view(B, T, -1, hd).transpose(1, 2)
        if position_ids is None:
            if cache_position is None:
                start = past.get_seq_length(layer_idx) if past is not None else 0
                cache_position = torch.arange(start, start + T, device=hidden_states.device)
            position_ids = cache_position.unsqueeze(0)
        if position_embeddings is None:
            position_embeddings = rotary(q, position_ids)
        h = hidden_states.float()
        rk = _unit(ranks, layer_idx, "k")
        rv = _unit(ranks, layer_idx, "v")
        with torch.autocast(device_type=h.device.type, enabled=False):
            k_lat = (h @ factors["k"][1][:rk].T).unsqueeze(1)
            v_lat = (h @ factors["v"][1][:rv].T).unsqueeze(1)
            all_positions = position_ids
            if past is not None:
                if not isinstance(past, LlamaLatentCache):
                    raise ValueError("Expected a LlamaLatentCache")
                k_lat, v_lat = past.update(k_lat.to(past.latent_dtype), v_lat.to(past.latent_dtype),
                                           layer_idx, {"position_ids": position_ids})
                all_positions = past.layers[layer_idx].positions
            k = (k_lat.squeeze(1).float() @ factors["k"][0][:, :rk].T)
            v = (v_lat.squeeze(1).float() @ factors["v"][0][:, :rv].T)
            if attn.k_proj.bias is not None:
                k = k + attn.k_proj.bias.float()
            if attn.v_proj.bias is not None:
                v = v + attn.v_proj.bias.float()
        total = k.shape[1]
        k = k.to(q.dtype).view(B, total, n_kv, hd).transpose(1, 2)
        v = v.to(q.dtype).view(B, total, n_kv, hd).transpose(1, 2)
        # Query uses HF's current positions; reconstructed keys use stored positions.
        cos, sin = position_embeddings
        q, _ = apply_rotary_pos_emb(q, q, cos, sin)
        cos_k, sin_k = rotary(k, all_positions)
        _, k = apply_rotary_pos_emb(k, k, cos_k, sin_k)
        out, weights = eager_attention_forward(attn, q, k, v, attention_mask,
                                                scaling=attn.scaling, dropout=0.0)
        return attn.o_proj(out.reshape(B, T, -1).contiguous()), weights
    return forward


def uninstall(model):
    """Restore the exact methods present before installation; safe to call twice."""
    state = getattr(model, "_llama_latent_state", None)
    if state is not None:
        originals, hook = state
        hook.remove()
        for layer, original in zip(model.model.layers, originals):
            layer.self_attn.forward = original
        del model._llama_latent_state
