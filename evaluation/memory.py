"""Cache-byte accounting, memory categories, and retained-history detection (O3).

Categories are kept separate, as the protocol requires:
  latent cache   persistent per-token K/V storage (what the budget constrains)
  factors        fixed reconstruction weights (model memory, reported separately)
  weights        model parameters
  peak runtime   max allocated device memory during a pass (includes reconstructed K/V)
"""
import gc
import warnings

import torch


def tensor_bytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors if isinstance(t, torch.Tensor))


def nominal_cache_bytes(ranks, n_tokens, bytes_per_element, batch_size=1):
    """batch x tokens x bytes/element x sum of all K and V ranks. ranks: [{'k': r, 'v': r}, ...]."""
    return batch_size * n_tokens * bytes_per_element * sum(u["k"] + u["v"] for u in ranks)


def full_cache_bytes(n_layers, kv_width, n_tokens, bytes_per_element, batch_size=1):
    """Uncompressed K+V history for the same tokens; kv_width = n_kv_heads * head_dim."""
    return batch_size * n_tokens * bytes_per_element * 2 * n_layers * kv_width


def reconcile(lm, ranks, n_tokens, bytes_per_element, batch_size=1):
    measured = lm.cache_bytes()
    nominal = nominal_cache_bytes(ranks, n_tokens, bytes_per_element, batch_size)
    return {"measured_cache_bytes": measured, "nominal_cache_bytes": nominal,
            "metadata_bytes": measured - nominal, "match": measured == nominal}


def factor_bytes(factors, ranks, bytes_per_element):
    """Bytes of the factor slices actually used at runtime: U_r*S_r [out, r] and Vh_r [r, in]."""
    total = 0
    for f, r in zip(factors, ranks):
        for u in ("k", "v"):
            U, _, Vh = f[u]
            total += (U.shape[0] * r[u] + r[u] * Vh.shape[1]) * bytes_per_element
    return total


def weight_bytes(model):
    return tensor_bytes(model.parameters()) + tensor_bytes(model.buffers())


def peak_memory(fn, device):
    """Run fn() and return (result, peak allocated bytes); peak is None off CUDA."""
    if torch.device(device).type != "cuda":
        return fn(), None
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    result = fn()
    torch.cuda.synchronize(device)
    return result, torch.cuda.max_memory_allocated(device)


def find_full_history(model, n_tokens, kv_width, batch_size=1, exclude=()):
    """Live non-parameter tensors shaped like a full per-layer K or V history.

    Call after stepping n_tokens through the LM with the cache still populated. A tensor with a
    dimension equal to n_tokens whose other dims multiply to batch*kv_width is the shape of an
    uncompressed K or V history. A full-rank latent has the same size, so pass the cache's own
    tensors in `exclude`. Heuristic: it sees tensors reachable by the garbage collector.
    """
    params = {p.data_ptr() for p in model.parameters()} | {b.data_ptr() for b in model.buffers()}
    params |= {t.data_ptr() for t in exclude if isinstance(t, torch.Tensor)}
    hits = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # isinstance on lazy modules can emit deprecation noise
        live = [o for o in gc.get_objects() if isinstance(o, torch.Tensor)]
    for obj in live:
        if obj.data_ptr() in params:
            continue
        shape = tuple(obj.shape)
        if n_tokens in shape and obj.numel() == batch_size * n_tokens * kv_width:
            hits.append(shape)
    return hits
