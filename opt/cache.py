"""Latent K/V cache: per layer, only the rank-r latents of past tokens are kept."""
import torch


class LatentCache:
    def __init__(self, n_layers):
        self.n_layers = n_layers
        self.reset()

    def reset(self):
        self.k = [None] * self.n_layers
        self.v = [None] * self.n_layers

    def append(self, layer_idx, k_lat, v_lat):
        """k_lat [B, T, r_k], v_lat [B, T, r_v]; returns the full latent history for the layer."""
        if self.k[layer_idx] is None:
            self.k[layer_idx], self.v[layer_idx] = k_lat, v_lat
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k_lat], dim=1)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v_lat], dim=1)
        return self.k[layer_idx], self.v[layer_idx]

    def n_tokens(self):
        return 0 if self.k[0] is None else self.k[0].shape[1]

    def byte_count(self):
        return sum(t.numel() * t.element_size() for t in self.k + self.v if t is not None)
