import pytest
import torch

from research.gpu_pilot import run


def test_gpu_pilot_refuses_cpu_fallback(monkeypatch):
    monkeypatch.setattr(torch.cuda,"is_available",lambda:False)
    with pytest.raises(RuntimeError,match="will not silently run on CPU"):
        run("qwen05")


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA hardware required")
def test_cuda_full_rank_gate_with_cpu_factors_and_evaluator_inputs():
    from tests.llama.test_static import fixture
    from runner.llama import factorize_model
    from research.verification import verify_latent_path
    from evaluation.lm import HFCachedLM
    from evaluation.nll import token_logprobs
    from adapters.latent_lm import LatentLM
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    model=fixture().to("cuda")
    factors,_=factorize_model(model)
    ids=torch.tensor([[1,2,3,4,5,6,7,8,9]])
    assert verify_latent_path(model,factors,ids.to("cuda"))["passed"]
    reference=token_logprobs(HFCachedLM(model),ids,5)
    lm=LatentLM(model,factors)
    try:
        actual=token_logprobs(lm,ids,5)
        torch.testing.assert_close(actual,reference,atol=1e-5,rtol=1e-5)
    finally:
        lm.close()
