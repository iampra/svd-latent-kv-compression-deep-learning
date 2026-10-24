import math
import sys
from pathlib import Path

import pytest
import torch
from transformers import OPTConfig, OPTForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import memory, nll, tasks
from evaluation.lm import HFCachedLM

VOCAB = 97


@pytest.fixture(scope="module")
def tiny_opt():
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=VOCAB, hidden_size=32, ffn_dim=64, num_hidden_layers=2,
                    num_attention_heads=4, max_position_embeddings=128, word_embed_proj_dim=32)
    return OPTForCausalLM(cfg).eval()


@pytest.fixture(scope="module")
def ids():
    torch.manual_seed(1)
    return torch.randint(3, VOCAB, (40,))


def oneshot_logprobs(model, ids):
    with torch.no_grad():
        logits = model(input_ids=ids[None], use_cache=False).logits[0, :-1].float()
    return torch.log_softmax(logits, -1).gather(-1, ids[1:, None]).squeeze(-1)


@pytest.mark.parametrize("chunk", [1, 7, 16, 64])
def test_chunked_matches_oneshot(tiny_opt, ids, chunk):
    got = nll.token_logprobs(HFCachedLM(tiny_opt), ids, chunk)
    assert got.shape == (ids.numel() - 1,)
    torch.testing.assert_close(got, oneshot_logprobs(tiny_opt, ids), atol=1e-5, rtol=1e-5)


def test_reset_isolates_sequences(tiny_opt, ids):
    lm = HFCachedLM(tiny_opt)
    fresh = nll.token_logprobs(lm, ids, 8)
    lm.step(torch.randint(3, VOCAB, (1, 20)))  # leave junk history behind
    torch.testing.assert_close(nll.token_logprobs(lm, ids, 8), fresh)


def test_perplexity_is_exp_of_token_mean(tiny_opt):
    torch.manual_seed(2)
    windows = torch.randint(3, VOCAB, (3, 17))
    r = nll.perplexity(HFCachedLM(tiny_opt), windows, 5)
    assert r["n_tokens"] == 3 * 16
    want = -torch.cat([oneshot_logprobs(tiny_opt, w) for w in windows]).double().mean().item()
    assert r["mean_nll"] == pytest.approx(want, rel=1e-5)
    assert r["ppl"] == pytest.approx(math.exp(want), rel=1e-5)


class ToyLM:
    """Logits depend only on the current token: p(next = (x+1) % V) is high. History-free."""
    device = torch.device("cpu")

    def reset(self):
        pass

    def step(self, input_ids):
        logits = torch.full((1, input_ids.shape[1], VOCAB), -5.0)
        logits[0, torch.arange(input_ids.shape[1]), (input_ids[0] + 1) % VOCAB] = 5.0
        return logits

    def cache_bytes(self):
        return 0


class ToyTokenizer:
    """One token per character, with a BOS id 0 prepended, like the OPT tokenizer."""

    def __call__(self, text):
        return type("Enc", (), {"input_ids": [0] + [ord(c) % VOCAB for c in text]})()


def test_continuation_mask_scores_only_answer_tokens():
    lm, tok = ToyLM(), ToyTokenizer()
    ll, n = tasks.continuation_loglik(lm, tok, "ab", "cd")
    assert n == 2
    lp = torch.log_softmax(torch.tensor([5.0] + [-5.0] * (VOCAB - 1)), 0)
    # 'b'->'c' and 'c'->'d' are both the predicted successor, so each scores the high logprob
    assert ll == pytest.approx(2 * lp[0].item(), rel=1e-6)


def test_multiple_choice_picks_likely_candidate():
    ex = {"id": "x", "goal": "a", "choices": ["zz", "bc"], "label": 1}
    r = tasks.piqa(ToyLM(), ToyTokenizer(), [ex])
    assert r["acc"] == 1.0 and r["per_example"][0]["pred"] == 1
    assert r["per_example"][0]["n_cont_tokens"] == [3, 3]  # leading space is part of the answer


def test_byte_accounting_and_history_detector(tiny_opt):
    lm = HFCachedLM(tiny_opt)
    lm.step(torch.randint(3, VOCAB, (1, 23)))
    ranks = [{"k": 32, "v": 32}] * 2  # uncompressed: rank == kv width
    r = memory.reconcile(lm, ranks, 23, 4)
    assert r["match"], r
    assert r["measured_cache_bytes"] == memory.full_cache_bytes(2, 32, 23, 4)
    # the stock cache keeps full K/V history; the detector must see it
    assert len(memory.find_full_history(tiny_opt, 23, 32)) >= 4
