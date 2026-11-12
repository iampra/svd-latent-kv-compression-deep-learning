import copy
from types import SimpleNamespace

import pytest
import torch

from tests.llama.test_static import fixture
from evaluation.lm import HFCachedLM
from evaluation.half_cache import HalfStorageLM
from evaluation.branched_tasks import score_candidates
from evaluation.tasks import continuation_loglik
from adapters.static_latent import StaticLatentLM
from runner.llama import factorize_model


class Tokenizer:
    def __call__(self, text):
        return SimpleNamespace(input_ids=[1] + [ord(c) % 60 + 2 for c in text])


def test_declared_independent_scoring_never_enters_model_branch(monkeypatch):
    import evaluation.branched_tasks as scoring
    calls=[]
    def independent(lm,tok,context,answer):
        calls.append((context,answer))
        return (-float(len(answer)),len(answer))
    monkeypatch.setattr(scoring,"continuation_loglik",independent)
    # No model attribute: entering the optimized path would fail.
    lm=SimpleNamespace(allow_prefix_branching=False)
    assert scoring.score_candidates(lm,None,"prompt",["a","bc"])==[(-1.,1),(-2.,2)]
    assert calls==[("prompt","a"),("prompt","bc")]


@pytest.mark.parametrize("family", ["qwen2", "llama"])
@pytest.mark.parametrize("kind", ["native", "half", "static"])
def test_branch_scores_match_independent_candidates(family, kind):
    model = fixture(family)
    if kind == "static":
        factors, _ = factorize_model(model)
        ranks = {f"L{i:02d}_{u}":len(t[1])//2 for i,kv in factors.items() for u,t in kv.items()}
        lm = StaticLatentLM(model, ranks, factors)
    else:
        lm = (HalfStorageLM if kind == "half" else HFCachedLM)(model)
    tok = Tokenizer()
    answers = ["x", " longer", "short", "ab"]
    reference = [continuation_loglik(lm, tok, "Question?", a) for a in answers]
    lm.step(torch.tensor([[1, 2, 3]]))
    actual = score_candidates(lm, tok, "Question?", answers)
    assert [n for _,n in actual] == [n for _,n in reference]
    torch.testing.assert_close(torch.tensor([s for s,_ in actual]),
                               torch.tensor([s for s,_ in reference]), atol=1e-5, rtol=1e-6)
    assert lm.cache_bytes() == 0


@pytest.mark.parametrize("family", ["qwen2", "llama"])
def test_half_storage_bytes_decode_and_reset(family):
    model = fixture(family)
    half = HalfStorageLM(model)
    native = HFCachedLM(copy.deepcopy(model))
    ids = torch.tensor([[1, 4, 7, 3, 8, 9, 2]])
    reference = native.step(ids)
    actual = torch.cat([half.step(ids[:, :4]), half.step(ids[:, 4:])], 1)
    assert half.cache_bytes()*2 == native.cache_bytes()
    assert all(l.keys.dtype == torch.float16 and l.values.dtype == torch.float16 for l in half.cache.layers)
    torch.testing.assert_close(actual, reference, atol=2e-4, rtol=1e-3)
    half.reset()
    assert half.cache_bytes() == 0
    torch.testing.assert_close(half.step(ids), actual, atol=1e-6, rtol=1e-5)
