import torch

class LatentKVCache:
    def __init__(self, n_layers, dtype=torch.float32, device="cuda"):
        self.n_layers = n_layers
        self.dtype = dtype
        self.device = device
        self.reset()

    def reset(self):
        self.k = [None] * self.n_layers
        self.v = [None] * self.n_layers
        self.pos = 0

    def append(self, layer_idx, k_lat, v_lat):
        k_lat = k_lat.to(self.device, dtype=self.dtype)
        v_lat = v_lat.to(self.device, dtype=self.dtype)
        if self.k[layer_idx] is None:
            self.k[layer_idx] = k_lat
            self.v[layer_idx] = v_lat
        else:
            self.k[layer_idx] = torch.cat([self.k[layer_idx], k_lat], dim=-1)
            self.v[layer_idx] = torch.cat([self.v[layer_idx], v_lat], dim=-1)

    def n_tokens(self, layer_idx):
        return 0 if self.k[layer_idx] is None else self.k[layer_idx].shape[-1]

    def byte_count(self):
        return sum(t.numel() * t.element_size() for t in (self.k + self.v) if t is not None)


    def reconstruct(self, layer_idx, unit, factors):
        lat = self.k[layer_idx] if unit == "k" else self.v[layer_idx]
        if lat is None:
            return None
        U, S, Vh = factors[layer_idx][unit]
        r = lat.shape[1]
        W = (U[:, :r].to(lat.device, torch.float32) * S[:r].to(lat.device, torch.float32))
        return torch.einsum("or,brt->bot", W, lat.float())
