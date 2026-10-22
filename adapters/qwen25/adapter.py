import types
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention

def _rotate_half(x):
    x1 = x[..., :x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2:]
    return torch.cat([-x2, x1], dim=-1)

def _rope(x, cos, sin):
    return x * cos.unsqueeze(1) + _rotate_half(x) * sin.unsqueeze(1)

def make_patched_forward(attn, layer_idx, factors, ranks, cache, rotary_emb):
    def patched(hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
        B, T, _ = hidden_states.shape
        n_q = attn.config.num_attention_heads
        n_kv = attn.config.num_key_value_heads
        hd = attn.head_dim
        scaling = attn.scaling
        rep = n_q // n_kv

        q = attn.q_proj(hidden_states).view(B, T, n_q, hd).transpose(1, 2)

        rk = ranks[layer_idx]["k"]
        rv = ranks[layer_idx]["v"]
        Uk, Sk, Vhk = factors[layer_idx]["k"]
        Uv, Sv, Vhv = factors[layer_idx]["v"]

        h32 = hidden_states.float()
        cache.append(
            layer_idx,
            (h32 @ Vhk[:rk].to(h32.device).T).transpose(1, 2),
            (h32 @ Vhv[:rv].to(h32.device).T).transpose(1, 2),
        )

        lat_k = cache.k[layer_idx].float()
        lat_v = cache.v[layer_idx].float()
        T_total = lat_k.shape[-1]
        offset = T_total - T

        Wk = Uk[:, :rk].to(h32.device) * Sk[:rk].to(h32.device)
        Wv = Uv[:, :rv].to(h32.device) * Sv[:rv].to(h32.device)

        k_full = torch.einsum("or,brt->bot", Wk, lat_k)
        v_full = torch.einsum("or,brt->bot", Wv, lat_v)

        k = k_full.transpose(1, 2).reshape(B, T_total, n_kv, hd).transpose(1, 2)
        v = v_full.transpose(1, 2).reshape(B, T_total, n_kv, hd).transpose(1, 2)

        if attn.k_proj.bias is not None:
            k = k + attn.k_proj.bias.view(1, n_kv, 1, hd).float()
        if attn.v_proj.bias is not None:
            v = v + attn.v_proj.bias.view(1, n_kv, 1, hd).float()

        k = k.to(hidden_states.dtype).repeat_interleave(rep, dim=1)
        v = v.to(hidden_states.dtype).repeat_interleave(rep, dim=1)

        pos_full = torch.arange(T_total, device=hidden_states.device).unsqueeze(0)
        cos_full, sin_full = rotary_emb(v, pos_full)
        cos_full = cos_full.to(hidden_states.dtype)
        sin_full = sin_full.to(hidden_states.dtype)

        q = _rope(q, cos_full[:, offset:offset + T], sin_full[:, offset:offset + T])
        k = _rope(k, cos_full, sin_full)

        scores = torch.matmul(q, k.transpose(2, 3)) * scaling
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
        out = torch.matmul(probs, v)
        out = out.transpose(1, 2).contiguous().view(B, T, -1)
        return attn.o_proj(out), None
    return patched

def install(model, factors, ranks, cache):
    rotary = model.model.rotary_emb
    for i, layer in enumerate(model.model.layers):
        layer.self_attn.forward = make_patched_forward(
            layer.self_attn, i, factors, ranks, cache, rotary
        )

def uninstall(model):
    for layer in model.model.layers:
        layer.self_attn.forward = types.MethodType(Qwen2Attention.forward, layer.self_attn)
