import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

from adapters.latent_lm import LatentLM
from evaluation import nll
from evaluation.lm import HFCachedLM
from runner.llama import factorize_model


@torch.inference_mode()
def test_qwen2_shared_cached_lm_full_rank_updates_and_reset():
    torch.set_num_threads(1)
    torch.manual_seed(4)
    config = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         max_position_embeddings=128)
    config._attn_implementation = "eager"
    model = Qwen2ForCausalLM(config).eval()
    ids = torch.randint(0, 64, (1, 13))
    reference = nll.token_logprobs(HFCachedLM(model), ids, 5)
    factors, _ = factorize_model(model)
    lm = LatentLM(model, factors)
    try:
        torch.testing.assert_close(nll.token_logprobs(lm, ids, 3), reference, atol=1e-5, rtol=1e-5)
        full = lm.flat_ranks()
        lm.set_ranks({unit: rank // 2 for unit, rank in full.items()})
        lm.step(ids)
        assert lm.cache_bytes() == 13 * 4 * sum(rank // 2 for rank in full.values())
        lm.set_ranks(full)
        assert lm.cache_bytes() == 0
        torch.testing.assert_close(nll.token_logprobs(lm, ids, 7), reference, atol=1e-5, rtol=1e-5)
        with pytest.raises(ValueError):
            lm.set_ranks({unit: 0 for unit in full})
    finally:
        lm.close()
    assert not hasattr(model, "_llama_latent_state")
