"""Shared-prefix candidate scoring, checked against the independent scorer."""
import torch
import torch.nn.functional as F

from evaluation.tasks import encode_pair, continuation_loglik


@torch.inference_mode()
def score_candidates(lm, tokenizer, context, continuations):
    if not getattr(lm, "allow_prefix_branching", True):
        return [continuation_loglik(lm, tokenizer, context, c) for c in continuations]
    pairs = [encode_pair(tokenizer, context, c) for c in continuations]
    n = pairs[0][1]
    prefix = pairs[0][0][:n]
    if n < 1 or any(k != n or ids[:n] != prefix or len(ids) <= n for ids, k in pairs):
        return [continuation_loglik(lm, tokenizer, context, c) for c in continuations]
    answers = [ids[n:] for ids, _ in pairs]
    lm.reset()
    try:
        out = lm.model(input_ids=torch.tensor([prefix], device=lm.device),
                       past_key_values=lm.cache, use_cache=True, logits_to_keep=1)
        lm.cache = out.past_key_values
        first = F.log_softmax(out.logits[0, -1].float(), -1)
        scores = [float(first[a[0]].double()) for a in answers]
        width = max(len(a) for a in answers) - 1
        if width:
            lm.cache.batch_repeat_interleave(len(answers))
            inputs = torch.zeros((len(answers), width), dtype=torch.long, device=lm.device)
            mask = torch.zeros((len(answers), n + width), dtype=torch.long, device=lm.device)
            mask[:, :n] = 1
            for i, a in enumerate(answers):
                if len(a) > 1:
                    inputs[i, :len(a)-1] = torch.tensor(a[:-1], device=lm.device)
                    mask[i, n:n+len(a)-1] = 1
            out = lm.model(input_ids=inputs, attention_mask=mask,
                           past_key_values=lm.cache, use_cache=True)
            for i, a in enumerate(answers):
                if len(a) > 1:
                    lp = F.log_softmax(out.logits[i, :len(a)-1].float(), -1)
                    target = torch.tensor(a[1:], device=lm.device)
                    scores[i] += float(lp.gather(-1, target[:, None]).double().sum())
        return [(s, len(a)) for s, a in zip(scores, answers)]
    finally:
        lm.reset()
