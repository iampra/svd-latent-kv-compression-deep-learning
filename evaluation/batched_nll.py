"""Opt-in scorer for independent, equal-length documents; legacy scorer unchanged."""
import torch


@torch.inference_mode()
def mean_nll(lm, sequences, chunk_size=1024, batch_size=1):
    if type(batch_size) is not int or batch_size < 1 or type(chunk_size) is not int or chunk_size < 1:
        raise ValueError("batch_size and chunk_size must be positive integers")
    if sequences.ndim != 2 or sequences.shape[0] < 1 or sequences.shape[1] < 2:
        raise ValueError("Supply nonempty, equal-length documents [N, T], T >= 2; no padding")
    if sequences.dtype != torch.long:
        raise ValueError("Token IDs must have dtype torch.long")
    # Stage once, not on every chunk. Callers can keep these inputs resident across trials.
    ids = sequences.to(lm.device)
    sums = []
    length = ids.shape[1]
    try:
        for start in range(0, len(ids), batch_size):
            batch = ids[start:start + batch_size]
            lm.reset()
            token_scores = []
            for s in range(0, length - 1, chunk_size):
                e = min(s + chunk_size, length)
                logits = lm.step(batch[:, s:e])
                count = min(e, length - 1) - s
                lp = torch.log_softmax(logits[:, :count].float(), dim=-1)
                targets = batch[:, s + 1:s + 1 + count]
                token_scores.append(lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1))
                del logits, lp
            # Keep the legacy order: concatenate float32 token scores, then sum in float64.
            sums.append(-torch.cat(token_scores, dim=1).double().sum(dim=1))
    finally:
        lm.reset()  # also drop partially populated caches after an exception/OOM
    values = torch.cat(sums).cpu().tolist()  # one small host transfer per corpus
    per = [{"nll_sum": value, "n_tokens": length - 1} for value in values]
    total = sum(values)
    tokens = len(values) * (length - 1)
    return {"total_nll": total, "n_tokens": tokens, "mean_nll": total / tokens,
            "per_sequence": per}
