"""Weight SVD of every OPT layer's full k_proj and v_proj (FP32, computed once per checkpoint)."""
import hashlib
from pathlib import Path

import torch

FRACS = [i / 8 for i in range(1, 9)]
UNITS = ("k", "v")


def candidate_ranks(out_dim, in_dim):
    max_rank = min(out_dim, in_dim)
    ranks = sorted({int(round(out_dim * f)) for f in FRACS})
    return [min(max(r, 1), max_rank) for r in ranks]


def factorize_model(model):
    """[{'k': (U, S, Vh), 'v': ...} per layer], FP32 on CPU, W = U diag(S) Vh."""
    out = []
    for layer in model.model.decoder.layers:
        attn = layer.self_attn
        out.append({u: torch.linalg.svd(getattr(attn, f"{u}_proj").weight.detach().float().cpu(),
                                        full_matrices=False) for u in UNITS})
    return out


def rank_grids(factors):
    return [{u: candidate_ranks(f[u][0].shape[0], f[u][2].shape[1]) for u in UNITS} for f in factors]


def discarded_energy(S, r):
    e = S.double() ** 2
    return (e[r:].sum() / e.sum()).item()


def factor_hash(factors):
    h = hashlib.sha256()
    for f in factors:
        for u in UNITS:
            for t in f[u]:
                h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()


def save_factors(factors, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i, f in enumerate(factors):
        torch.save({u: tuple(t.contiguous() for t in f[u]) for u in UNITS}, directory / f"layer{i:02d}.pt")
    return factor_hash(factors)


def load_factors(directory, n_layers):
    return [torch.load(Path(directory) / f"layer{i:02d}.pt") for i in range(n_layers)]


def spectra_rows(factors):
    rows = []
    for i, f in enumerate(factors):
        for u in UNITS:
            S = f[u][1]
            for j, s in enumerate(S.tolist()):
                rows.append({"layer": i, "unit": u, "index": j, "sigma": s})
    return rows
