import torch
from transformers import WhisperConfig, WhisperForConditionalGeneration

from adapters.whisper_self import CachedWhisper, WhisperSelfLatentLM
from compression.svd import factorize
from evaluation.nll import token_logprobs


@torch.inference_mode()
def test_whisper_self_full_rank_decode_and_separate_cross_cache():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    config = WhisperConfig(vocab_size=64, d_model=16, encoder_layers=1, decoder_layers=2,
        encoder_attention_heads=2, decoder_attention_heads=2, encoder_ffn_dim=32, decoder_ffn_dim=32,
        max_source_positions=8, max_target_positions=64, pad_token_id=0, bos_token_id=1,
        eos_token_id=2, decoder_start_token_id=1, suppress_tokens=[], begin_suppress_tokens=[])
    config._attn_implementation = "eager"
    model = WhisperForConditionalGeneration(config).eval()
    encoded = torch.randn(1, 8, 16)
    ids = torch.randint(3, 64, (1, 13))
    native = CachedWhisper(model)
    native.bind_audio(encoded)
    reference = token_logprobs(native, ids, 5)
    factors = {i: {u: factorize(getattr(l.self_attn, u+"_proj").weight) for u in ("k", "v")}
               for i, l in enumerate(model.model.decoder.layers)}
    lm = WhisperSelfLatentLM(model, factors)
    lm.bind_audio(encoded)
    try:
        torch.testing.assert_close(token_logprobs(lm, ids, 3), reference, atol=1e-5, rtol=1e-5)
        lm.set_ranks({f"L{i:02d}_{u}": 8 for i in factors for u in ("k", "v")})
        whole = lm.step(ids)
        parts = lm.parts()
        assert parts["self_attention_bytes"] == 13 * 4 * 4 * 8
        assert parts["cross_attention_bytes"] == 8 * 4 * 4 * 16
        lm.reset()
        chunked = torch.cat([lm.step(ids[:, :7]), lm.step(ids[:, 7:])], 1)
        torch.testing.assert_close(whole, chunked, atol=1e-5, rtol=1e-5)
    finally:
        lm.close()
