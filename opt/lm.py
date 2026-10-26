"""OPT with the latent cache installed, exposed through the shared evaluator interface."""
import torch

from opt.attention import LatentOPTAttention
from opt.cache import LatentCache


def full_ranks(grids):
    return [{u: g[u][-1] for u in ("k", "v")} for g in grids]


class OPTLatentLM:
    def __init__(self, model, factors, ranks):
        self.model = model
        p = next(model.parameters())
        self.device, self.dtype = p.device, p.dtype
        layers = model.model.decoder.layers
        self.cache = LatentCache(len(layers))
        self.ranks = [dict(r) for r in ranks]
        self.originals = [layer.self_attn for layer in layers]
        for i, layer in enumerate(layers):
            layer.self_attn = LatentOPTAttention(layer.self_attn, i, factors[i], self.ranks,
                                                 self.cache, self.dtype, self.device)

    def set_ranks(self, ranks):
        for cur, new in zip(self.ranks, ranks):
            cur.update(new)
        self.reset()

    def reset(self):
        self.cache.reset()

    @torch.no_grad()
    def step(self, input_ids):
        input_ids = input_ids.to(self.device)
        start = self.cache.n_tokens()
        pos = torch.arange(start, start + input_ids.shape[1], device=self.device)[None].expand(input_ids.shape[0], -1)
        return self.model(input_ids=input_ids, position_ids=pos, use_cache=False).logits

    def cache_bytes(self):
        return self.cache.byte_count()

    def prepared_basis_bytes(self):
        """Actual full up/down tensor payload retained on the model device.

        Rank changes slice these bases; they do not free their storage. This
        excludes original model weights and separately retained source factors.
        """
        tensors = {}
        for layer in self.model.model.decoder.layers:
            if not isinstance(layer.self_attn, LatentOPTAttention):
                continue
            for mapping in (layer.self_attn.up, layer.self_attn.down):
                for tensor in mapping.values():
                    tensors[tensor.data_ptr()] = tensor
        return sum(t.numel()*t.element_size() for t in tensors.values())

    def uninstall(self):
        for layer, orig in zip(self.model.model.decoder.layers, self.originals):
            layer.self_attn = orig
        self.reset()
