import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.cache_utils import DynamicCache

from adapters.llama import LlamaLatentCache, install, uninstall
from protocol import latent_bytes
from runner.llama import factorize_model, mean_nll, verify


@pytest.fixture
def setup_model():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    cfg = LlamaConfig(vocab_size=53, hidden_size=32, intermediate_size=48,
                       num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                       max_position_embeddings=128, attention_bias=True,
                       rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0,
                                        "factor": 32.0, "low_freq_factor": 1.0,
                                        "high_freq_factor": 4.0, "original_max_position_embeddings": 64})
    cfg._attn_implementation = "eager"
    model = LlamaForCausalLM(cfg).eval()
    # Nonzero biases ensure parity actually covers post-reconstruction bias.
    with torch.no_grad():
        for layer in model.model.layers:
            layer.self_attn.k_proj.bias.uniform_(-0.1, 0.1)
            layer.self_attn.v_proj.bias.uniform_(-0.1, 0.1)
    factors, _ = factorize_model(model)
    ranks = {i: {kind: len(t[1]) for kind, t in kv.items()} for i, kv in factors.items()}
    return model, factors, ranks


def test_full_rank_split_multitoken_reset_and_bytes(setup_model):
    model, factors, _ = setup_model
    ids = torch.randint(0, 53, (2, 13))
    report = verify(model, factors, ids)
    assert report["passed"]
    assert report["full_rank_max_abs"] < 2e-5
    assert report["reset_max_abs"] == 0
    assert not hasattr(model, "_llama_latent_state")


@torch.inference_mode()
def test_truncated_matches_explicit_weight_svd_and_causal_mask(setup_model):
    model, factors, ranks = setup_model
    for kv in ranks.values():
        kv.update(k=4, v=8)
    ids = torch.randint(0, 53, (1, 9))
    install(model, factors, ranks)
    cache = LlamaLatentCache(2)
    actual = model(ids, past_key_values=cache, use_cache=True).logits
    assert cache.byte_count() == latent_bytes(ranks, 9)
    assert cache.layers[0].keys.shape == (1, 1, 9, 4)
    assert cache.layers[0].values.shape == (1, 1, 9, 8)
    cache.reset()
    chunks = [model(ids[:, :4], past_key_values=cache, use_cache=True).logits,
              model(ids[:, 4:7], past_key_values=cache, use_cache=True).logits,
              model(ids[:, 7:], past_key_values=cache, use_cache=True).logits]
    torch.testing.assert_close(torch.cat(chunks, 1), actual, atol=2e-5, rtol=2e-5)
    uninstall(model)
    for i, layer in enumerate(model.model.layers):
        for kind in ("k", "v"):
            U, S, Vh = factors[i][kind]
            r = ranks[i][kind]
            getattr(layer.self_attn, kind + "_proj").weight.copy_((U[:, :r] * S[:r]) @ Vh[:r])
    reference = model(ids, use_cache=False).logits
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)


@torch.inference_mode()
def test_left_padding_and_nonzero_positions(setup_model):
    model, factors, ranks = setup_model
    ids = torch.randint(0, 53, (2, 8))
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1], [1] * 8])
    positions = (mask.cumsum(-1) - 1).clamp_min(0) + 17
    original = model(ids, attention_mask=mask, position_ids=positions, use_cache=False).logits
    install(model, factors, ranks)
    try:
        cache = LlamaLatentCache(2)
        whole = model(ids, attention_mask=mask, position_ids=positions, past_key_values=cache, use_cache=True).logits
        cache.reset()
        model(ids[:, :5], attention_mask=mask[:, :5], position_ids=positions[:, :5], past_key_values=cache, use_cache=True)
        tail = model(ids[:, 5:], attention_mask=mask, position_ids=positions[:, 5:], past_key_values=cache, use_cache=True).logits
        torch.testing.assert_close(whole[:, 2:], original[:, 2:], atol=2e-5, rtol=2e-5)
        torch.testing.assert_close(tail, whole[:, 5:], atol=2e-5, rtol=2e-5)
    finally:
        uninstall(model)


@torch.inference_mode()
def test_greedy_and_beam_generation_match(setup_model):
    model, factors, ranks = setup_model
    ids = torch.randint(3, 53, (1, 5))
    expected = [model.generate(ids, max_new_tokens=4, do_sample=False, num_beams=b, pad_token_id=0) for b in (1, 3)]
    install(model, factors, ranks)
    try:
        for b, reference in zip((1, 3), expected):
            actual = model.generate(ids, max_new_tokens=4, do_sample=False, num_beams=b, pad_token_id=0)
            assert torch.equal(actual, reference)
    finally:
        uninstall(model)


@torch.inference_mode()
def test_cache_reorder_crop_repeat_and_reset(setup_model):
    model, factors, ranks = setup_model
    install(model, factors, ranks)
    try:
        cache = model(torch.randint(0, 53, (2, 7)), use_cache=True).past_key_values
        assert isinstance(cache, LlamaLatentCache)
        positions = cache.layers[0].positions.clone()
        cache.batch_repeat_interleave(2)
        assert cache.layers[0].keys.shape[0] == 4
        cache.reorder_cache(torch.tensor([3, 0]))
        assert torch.equal(cache.layers[0].positions, positions[[1, 0]])
        cache.crop(-2)
        assert cache.get_seq_length() == 5
        assert cache.layers[0].positions.shape == (2, 5)
        cache.reset()
        assert cache.get_seq_length() == cache.byte_count() == cache.metadata_byte_count() == 0
    finally:
        uninstall(model)


def test_install_validation_and_exact_restoration(setup_model):
    model, factors, ranks = setup_model
    originals = [layer.self_attn.forward for layer in model.model.layers]
    invalid = {0: {"k": 0, "v": 16}, 1: ranks[1]}
    with pytest.raises(ValueError, match="Invalid rank"):
        install(model, factors, invalid)
    assert [l.self_attn.forward for l in model.model.layers] == originals
    install(model, factors, ranks)
    with pytest.raises(ValueError, match="already installed"):
        install(model, factors, ranks)
    with torch.inference_mode():
        ordinary = DynamicCache(config=model.config)
        # Populate a regular cache through its own update, then reject conversion.
        ordinary.update(torch.zeros(1, 2, 1, 8), torch.zeros(1, 2, 1, 8), 0)
        with pytest.raises(ValueError, match="populated ordinary"):
            model(torch.ones(1, 2, dtype=torch.long), past_key_values=ordinary, use_cache=True)
    uninstall(model)
    uninstall(model)
    assert [l.self_attn.forward for l in model.model.layers] == originals


def test_runner_resets_independent_sequences(setup_model):
    model, factors, ranks = setup_model
    units = {f"L{i:02d}_{kind}": rank for i, kv in ranks.items() for kind, rank in kv.items()}
    blocks = torch.randint(0, 53, (2, 9)).tolist()
    reference, native_bytes = mean_nll(model, blocks)
    compressed, actual = mean_nll(model, blocks, factors, units)
    assert compressed == pytest.approx(reference, abs=2e-6)
    assert actual == native_bytes
    assert not hasattr(model, "_llama_latent_state")
