"""OPT self-attention that stores K/V as SVD latents and reconstructs them on use.

    k_proj(h) = h W^T + b,  W = U S Vh
    latent    = h Vh_r^T            [T, r]   <- the only per-token K/V storage
    K         = latent (U_r S_r)^T + b

OPT has no RoPE: positions come from learned embeddings added to the input, so the
reconstructed K needs no rotation. The causal mask is built here from the cache offset,
so any chunk size works after any amount of history. Padding is not supported (batch
rows must be unpadded), which matches the batch-size-1 protocol.
"""
import torch
import torch.nn.functional as F
from torch import nn


class LatentOPTAttention(nn.Module):
    def __init__(self, orig, layer_idx, factors, ranks, cache, dtype, device):
        super().__init__()
        self.orig = orig  # keeps q_proj, out_proj, biases; restored on uninstall
        self.layer_idx = layer_idx
        self.ranks = ranks  # shared, mutable list of {'k': r, 'v': r}
        self.cache = cache
        self.num_heads, self.head_dim, self.scaling = orig.num_heads, orig.head_dim, orig.scaling
        # Plain attributes (not buffers) so model.parameters() stays the original weights.
        self.up, self.down, self.bias = {}, {}, {}
        for u in ("k", "v"):
            U, S, Vh = factors[u]
            self.up[u] = (U * S).to(device, dtype)          # [d_out, R]
            self.down[u] = Vh.to(device, dtype)             # [R, d_in]
            b = getattr(orig, f"{u}_proj").bias
            self.bias[u] = None if b is None else b.detach()

    def _rebuild(self, u, lat):
        r = lat.shape[-1]
        x = lat @ self.up[u][:, :r].T
        return x if self.bias[u] is None else x + self.bias[u]

    def forward(self, hidden_states, past_key_values=None, attention_mask=None, **kwargs):
        B, T, D = hidden_states.shape
        H, hd = self.num_heads, self.head_dim
        r = self.ranks[self.layer_idx]
        q = (self.orig.q_proj(hidden_states) * self.scaling).view(B, T, H, hd).transpose(1, 2)

        lat_k, lat_v = self.cache.append(self.layer_idx,
                                         hidden_states @ self.down["k"][:r["k"]].T,
                                         hidden_states @ self.down["v"][:r["v"]].T)
        T_all = lat_k.shape[1]
        k = self._rebuild("k", lat_k).view(B, T_all, H, hd).transpose(1, 2)
        v = self._rebuild("v", lat_v).view(B, T_all, H, hd).transpose(1, 2)

        causal = torch.ones(T, T_all, dtype=torch.bool, device=q.device).tril(diagonal=T_all - T)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=causal, scale=1.0)
        return self.orig.out_proj(out.transpose(1, 2).reshape(B, T, D)), None
