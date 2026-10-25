"""PIQA and ARC-Easy multiple-choice accuracy by candidate log-likelihood (O2).

Prompt formats and the context/continuation split follow lm-evaluation-harness so numbers
are comparable to published zero-shot results. Each candidate is scored as an independent
sequence (cache reset before and after), and only continuation tokens count.
"""
import torch

from evaluation.nll import DEFAULT_CHUNK, token_logprobs


def piqa_request(ex):
    return f"Question: {ex['goal']}\nAnswer:", [f" {c}" for c in ex["choices"]]


def arc_request(ex):
    return f"Question: {ex['question']}\nAnswer:", [f" {c}" for c in ex["choices"]]


def encode_pair(tokenizer, context, continuation):
    whole = tokenizer(context + continuation).input_ids
    ctx = tokenizer(context).input_ids
    return whole, len(ctx)


def continuation_loglik(lm, tokenizer, context, continuation, chunk_size=DEFAULT_CHUNK):
    whole, n_ctx = encode_pair(tokenizer, context, continuation)
    if n_ctx >= len(whole):
        raise ValueError(f"empty continuation for {continuation!r}")
    lp = token_logprobs(lm, torch.tensor(whole), chunk_size)
    # lp[i] scores token i+1, so continuation tokens n_ctx.. are lp[n_ctx-1:]
    cont = lp[n_ctx - 1:]
    return cont.double().sum().item(), cont.numel()


def evaluate_multiple_choice(lm, tokenizer, examples, request_fn, chunk_size=DEFAULT_CHUNK):
    rows = []
    for ex in examples:
        context, conts = request_fn(ex)
        scored = [continuation_loglik(lm, tokenizer, context, c, chunk_size) for c in conts]
        ll = [s for s, _ in scored]
        ll_norm = [s / len(c) for s, c in zip(ll, conts)]
        pred = max(range(len(ll)), key=ll.__getitem__)
        pred_norm = max(range(len(ll_norm)), key=ll_norm.__getitem__)
        rows.append({
            "id": ex["id"], "label": ex["label"], "pred": pred, "pred_norm": pred_norm,
            "correct": pred == ex["label"], "correct_norm": pred_norm == ex["label"],
            "loglik": ll, "n_cont_tokens": [n for _, n in scored],
        })
    n = len(rows)
    return {
        "n": n,
        "acc": sum(r["correct"] for r in rows) / n,
        "acc_norm": sum(r["correct_norm"] for r in rows) / n,
        "per_example": rows,
    }


def piqa(lm, tokenizer, examples, chunk_size=DEFAULT_CHUNK):
    return evaluate_multiple_choice(lm, tokenizer, examples, piqa_request, chunk_size)


def arc_easy(lm, tokenizer, examples, chunk_size=DEFAULT_CHUNK):
    return evaluate_multiple_choice(lm, tokenizer, examples, arc_request, chunk_size)
