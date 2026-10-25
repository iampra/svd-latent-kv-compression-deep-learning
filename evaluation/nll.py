"""Teacher-forced NLL and perplexity through a CachedLM (O2).

Sequences are fed in chunks of `chunk_size` tokens; every chunk after the first attends to
history that came out of the cache, so the scores exercise the cached decode path. With a
causal model the result does not depend on chunk_size (tests check 1 vs. larger chunks);
larger chunks are only faster.
"""
import math

import torch

DEFAULT_CHUNK = 128


@torch.no_grad()
def token_logprobs(lm, input_ids, chunk_size=DEFAULT_CHUNK):
    """log p(x_t | x_<t) for t = 1..T-1 of one sequence [T] or [1, T]; returns float32 [T-1]."""
    ids = input_ids.view(1, -1)
    T = ids.shape[1]
    lm.reset()
    out = []
    for s in range(0, T, chunk_size):
        e = min(s + chunk_size, T)
        logits = lm.step(ids[:, s:e])
        n_pred = min(e, T - 1) - s
        if n_pred <= 0:
            break
        lp = torch.log_softmax(logits[0, :n_pred].float(), dim=-1)
        tgt = ids[0, s + 1:s + 1 + n_pred].to(lp.device)
        out.append(lp.gather(-1, tgt[:, None]).squeeze(-1).cpu())
    lm.reset()
    return torch.cat(out)


def mean_nll(lm, sequences, chunk_size=DEFAULT_CHUNK):
    """Corpus NLL over independent sequences [N, T]: total loss / scored tokens."""
    per, total, n = [], 0.0, 0
    for seq in sequences:
        lp = token_logprobs(lm, seq, chunk_size)
        s = -lp.double().sum().item()
        per.append({"nll_sum": s, "n_tokens": lp.numel()})
        total += s
        n += lp.numel()
    return {"total_nll": total, "n_tokens": n, "mean_nll": total / n, "per_sequence": per}


def perplexity(lm, windows, chunk_size=DEFAULT_CHUNK):
    r = mean_nll(lm, windows, chunk_size)
    r["ppl"] = math.exp(r["mean_nll"])
    return r
