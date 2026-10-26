"""Fixed-rank deployment for the verified FP32 Llama/Qwen2 attention path.

Converting a model removes its original K/V weights. Reload the source model
to restore them; this class intentionally has no reversible rank-sweep state.
"""

import weakref

import torch
from torch import nn
from transformers import AutoConfig, AutoModelForCausalLM

from adapters.llama.adapter import _forward, _unit
from adapters.llama.cache import LlamaLatentCache
from protocol import ranks_from_units


class BiasOnly(nn.Module):
    def __init__(self, bias):
        super().__init__()
        self.register_buffer("bias", None if bias is None else bias.detach().clone())


class StaticAttention(nn.Module):
    def __init__(self, original, index, rotary, ranks, factors=None):
        super().__init__()
        self.q_proj, self.o_proj = original.q_proj, original.o_proj
        self.k_proj, self.v_proj = BiasOnly(original.k_proj.bias), BiasOnly(original.v_proj.bias)
        self.config, self.head_dim, self.scaling = original.config, original.head_dim, original.scaling
        self.num_key_value_groups = original.num_key_value_groups
        self.layer_idx = index
        self._rotary = weakref.ref(rotary)
        self._ranks = {index: dict(ranks)}
        for kind in ("k", "v"):
            projection = getattr(original, kind+"_proj")
            r = ranks[kind]
            if factors is None:
                up = torch.empty(projection.out_features, r, device=projection.weight.device)
                down = torch.empty(r, projection.in_features, device=projection.weight.device)
            else:
                U, S, Vh = factors[kind]
                up = (U[:, :r]*S[:r]).detach().to(projection.weight.device, torch.float32).contiguous()
                # A prefix view would retain the original full storage.
                down = Vh[:r].detach().clone(memory_format=torch.contiguous_format).to(projection.weight.device, torch.float32)
            self.register_buffer(kind+"_up", up)
            self.register_buffer(kind+"_down", down)

    def forward(self, hidden_states, *args, **kwargs):
        factors = {kind: (getattr(self, kind+"_up"), getattr(self, kind+"_down")) for kind in ("k", "v")}
        return _forward(self.layer_idx, factors, self._rotary(), self._ranks)(self, hidden_states, *args, **kwargs)


def install_static(model, ranks, factors=None):
    """Replace attention modules after validating all units, optionally on meta."""
    if model.training or model.config.model_type not in {"llama", "qwen2"}:
        raise ValueError("Expected an eval-mode Llama/Qwen2 model")
    if model.config._attn_implementation != "eager":
        raise ValueError("Static deployment currently requires eager attention")
    if hasattr(model, "_llama_latent_state") or any(isinstance(l.self_attn, StaticAttention) for l in model.model.layers):
        raise ValueError("Start from an unpatched model")
    if next(model.parameters()).dtype != torch.float32:
        raise ValueError("This deployment experiment supports FP32 only")
    if getattr(model.model.rotary_emb, "rope_type", "default") not in {"default", "llama3"}:
        raise ValueError("Unsupported dynamic rotary scheme")
    if ranks and isinstance(next(iter(ranks)), str) and next(iter(ranks)).startswith("L"):
        ranks = ranks_from_units(ranks)
    if set(ranks) != set(range(len(model.model.layers))):
        raise ValueError("Ranks must cover every layer")
    for i, layer in enumerate(model.model.layers):
        if set(ranks[i]) != {"k", "v"}:
            raise ValueError("Both K and V ranks are required")
        for kind in ("k", "v"):
            proj = getattr(layer.self_attn, kind+"_proj")
            r = ranks[i][kind]
            if type(r) is not int or not 1 <= r <= min(proj.weight.shape):
                raise ValueError("Invalid fixed rank")
            if factors is not None:
                U, S, Vh = _unit(factors, i, kind)
                if U.ndim!=2 or S.ndim!=1 or Vh.ndim!=2 or r>len(S) or U.shape != (proj.out_features, len(S)) or Vh.shape != (len(S), proj.in_features):
                    raise ValueError("Factor geometry mismatch")
                if not all(torch.isfinite(t).all() for t in (U, S, Vh)):
                    raise ValueError("Nonfinite factors")
    replacements = [StaticAttention(layer.self_attn, i, model.model.rotary_emb, ranks[i],
                     None if factors is None else {k: _unit(factors, i, k) for k in ("k", "v")})
                    for i, layer in enumerate(model.model.layers)]
    for layer, replacement in zip(model.model.layers, replacements):
        layer.self_attn = replacement
    model.eval()
    return model


def tensor_payload(model):
    """Count unique live tensor storage, including buffers and tied weights."""
    unique = {}
    for tensor in list(model.parameters())+list(model.buffers()):
        storage = tensor.untyped_storage()
        unique[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
    return sum(unique.values())


class StaticLatentLM:
    def __init__(self, model, ranks, factors=None, already_installed=False):
        if not already_installed:
            install_static(model, ranks, factors)
        self.model = model
        self.device = next(model.parameters()).device
        self.cache = LlamaLatentCache(len(model.model.layers), torch.float32)

    def reset(self):
        self.cache.reset()

    @torch.inference_mode()
    def step(self, input_ids, **kwargs):
        return self.model(input_ids=input_ids.to(self.device), past_key_values=self.cache, use_cache=True, **kwargs).logits

    def cache_bytes(self):
        return self.cache.byte_count()

    def close(self):
        self.reset()


def load_bundle(directory, condition):
    """Directly mmap common weights plus selected projections; no full SVD load."""
    import json
    from pathlib import Path
    directory = Path(directory)
    manifest = json.loads((directory/"manifest.json").read_text())
    info = manifest["conditions"][condition]
    config_dict = dict(manifest["model_config"])
    model_type = config_dict.pop("model_type")
    config = AutoConfig.for_model(model_type, **config_dict)
    config._attn_implementation = "eager"
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32).eval()
    # Nonpersistent rotary buffers are absent from the state dictionary.
    model.model.rotary_emb = type(model.model.rotary_emb)(config=config, device="cpu")
    if info["kind"] == "static":
        install_static(model, info["ranks"])
    common = torch.load(directory/"common.pt", mmap=True, weights_only=True, map_location="cpu")
    projections = torch.load(directory/info["weights_file"], mmap=True, weights_only=True, map_location="cpu")
    model.load_state_dict({**common, **projections}, strict=True, assign=True)
    model.tie_weights()
    model.eval()
    if any(t.is_meta for t in list(model.parameters())+list(model.buffers())):
        raise AssertionError("Unmaterialized model tensors")
    return model, info


def export_bundle(model, factors, allocations, directory, provenance):
    """Share the large unchanged trunk across native and static conditions."""
    from pathlib import Path
    from research.common import write_json, file_hash
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    state = model.state_dict()
    projection_keys = {key for key in state if key.endswith(("k_proj.weight", "v_proj.weight"))}
    torch.save({key:value for key,value in state.items() if key not in projection_keys}, directory/"common.pt")
    torch.save({key:state[key].detach().clone(memory_format=torch.contiguous_format) for key in projection_keys}, directory/"native.pt")
    conditions = {"native": {"kind":"native", "weights_file":"native.pt"}}
    for name, ranks in allocations.items():
        nested = ranks_from_units(ranks)
        weights = {}
        for i, kv in factors.items():
            for kind, (U,S,Vh) in kv.items():
                r = nested[i][kind]
                prefix = f"model.layers.{i}.self_attn.{kind}_"
                weights[prefix+"up"] = (U[:,:r]*S[:r]).detach().contiguous()
                weights[prefix+"down"] = Vh[:r].detach().clone(memory_format=torch.contiguous_format)
        filename = name+".pt"
        torch.save(weights, directory/filename)
        conditions[name] = {"kind":"static", "weights_file":filename, "ranks":ranks,
                            "projection_tensor_bytes":sum(t.numel()*t.element_size() for t in weights.values())}
    files = [directory/"common.pt"]+[directory/info["weights_file"] for info in conditions.values()]
    manifest = {"format":"shared-trunk-static-fp32-v1", "model_config":model.config.to_dict(),
        "conditions":conditions,"provenance":provenance,
        "file_hashes":{p.name:file_hash(p) for p in files}}
    write_json(directory/"manifest.json",manifest)
    return manifest
