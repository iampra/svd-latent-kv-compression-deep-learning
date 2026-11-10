import pytest
import torch

from adapters.latent_lm import LatentLM
from evaluation import batched_nll, nll
from evaluation.lm import HFCachedLM
from research.benchmark_calibration import compare
from runner.llama import factorize_model
from tests.llama.test_static import fixture


@pytest.mark.parametrize("family", ["qwen2", "llama"])
@pytest.mark.parametrize("chunk", [1, 5, 17])
@pytest.mark.parametrize("latent", [False, True])
def test_independent_documents_match_serial_with_partial_final_batch(family, chunk, latent):
    model = fixture(family)
    ids = torch.randint(0, 64, (5, 17))
    if latent:
        factors, _ = factorize_model(model)
        lm = LatentLM(model, factors)
        lm.set_ranks({f"L{i:02d}_{u}": len(t[1]) // 2
                      for i, kv in factors.items() for u, t in kv.items()})
    else:
        lm = HFCachedLM(model)
    try:
        reference = nll.mean_nll(lm, ids, chunk)
        lm.step(ids[:1, :4])  # deliberately leave history that must be discarded
        candidate = batched_nll.mean_nll(lm, ids, chunk, batch_size=2)
        assert candidate["n_tokens"] == 80
        assert compare(reference, candidate)["passed"]
        assert candidate["mean_nll"] == pytest.approx(reference["mean_nll"], abs=1e-6)
        assert lm.cache_bytes() == 0
    finally:
        if latent:
            lm.close()


def test_exception_resets_cache():
    class Broken:
        device = torch.device("cpu")
        resets = 0
        def reset(self):
            self.resets += 1
        def step(self, ids):
            raise RuntimeError("interrupted")
    lm = Broken()
    with pytest.raises(RuntimeError, match="interrupted"):
        batched_nll.mean_nll(lm, torch.ones((2, 3), dtype=torch.long))
    assert lm.resets == 2


@pytest.mark.parametrize("shape,batch,chunk", [((0, 3), 1, 2), ((2, 1), 1, 2), ((2, 3), 0, 2), ((2, 3), 1, 0)])
def test_invalid_inputs(shape, batch, chunk):
    with pytest.raises(ValueError):
        batched_nll.mean_nll(None, torch.ones(shape, dtype=torch.long), chunk, batch)


def test_agreement_rejects_perturbed_document_and_token_counts():
    ref = {"n_tokens": 4, "per_sequence": [{"nll_sum": 4., "n_tokens": 4}]}
    assert not compare(ref, {**ref, "n_tokens": 5})["passed"]
    assert not compare(ref, {**ref, "per_sequence": [{"nll_sum": 4.1, "n_tokens": 4}]})["passed"]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware required")
def test_cuda_batched_latent_matches_legacy():
    torch.backends.cuda.matmul.allow_tf32 = False
    model = fixture().to("cuda")
    factors, _ = factorize_model(model)
    lm = LatentLM(model, factors)
    try:
        ids = torch.randint(0, 64, (5, 17))
        assert compare(nll.mean_nll(lm, ids, 5), batched_nll.mean_nll(lm, ids.to("cuda"), 5, 2))["passed"]
    finally:
        lm.close()
