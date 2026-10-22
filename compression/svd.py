import hashlib
import torch

FRACS = [1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 1.0]

def candidate_ranks(out_dim, in_dim):
    max_rank = min(out_dim, in_dim)
    ranks = sorted(set(int(round(out_dim * f)) for f in FRACS))
    return [r for r in ranks if 1 <= r <= max_rank], max_rank

def factorize(W):
    return torch.linalg.svd(W.detach().to(torch.float32).cpu(), full_matrices=False)

def truncate(U, S, Vh, r):
    return U[:, :r].clone(), S[:r].clone(), Vh[:r, :].clone()

def reconstruct(U, S, Vh, r, device, dtype):
    return (U[:, :r].to(device, dtype) * S[:r].to(device, dtype)) @ Vh[:r, :].to(device, dtype)

def factor_hash(paths):
    h = hashlib.sha256()
    per = {}
    for p in sorted(paths):
        b = p.read_bytes()
        ph = hashlib.sha256(b).hexdigest()
        per[p.name] = ph
        h.update(p.name.encode()); h.update(ph.encode())
    return h.hexdigest(), per
