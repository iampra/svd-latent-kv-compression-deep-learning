import torch
from transformers import LlamaConfig, LlamaForCausalLM

from adapters.latent_lm import DecoderView, LatentLM
from research.run_video import EmbeddedNativeLM, answer_logits, score
from runner.llama import factorize_model


@torch.inference_mode()
def test_prepared_embedding_bridge_native_and_latent_payload():
    torch.set_num_threads(1)
    torch.manual_seed(8)
    config = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    view = DecoderView(model.model, model.lm_head).eval()
    ids = torch.randint(0, 64, (1, 12))
    embeds = model.get_input_embeddings()(ids)
    # Non-token visual vectors exercise the inputs_embeds path, not just IDs.
    embeds[:, 2:4] += torch.randn_like(embeds[:, 2:4])
    native = EmbeddedNativeLM(view)
    sample = {"clip": "synthetic_unit_test_only", "embeddings": embeds,
              "prompt_length": 8, "answer_ids": ids[0, 8:].tolist()}
    reference = answer_logits(native, sample)
    sample["teacher_logp"] = reference.log_softmax(-1)
    sample["teacher_prob"] = sample["teacher_logp"].exp()
    factors, _ = factorize_model(view)
    lm = LatentLM(view, factors)
    try:
        full = score(lm, [sample])
        assert full["mean_teacher_kl"] < 1e-6
        torch.testing.assert_close(answer_logits(lm, sample), reference, atol=1e-5, rtol=1e-5)
        ranks = {u: r//2 for u, r in lm.flat_ranks().items()}
        lm.set_ranks(ranks)
        compressed = score(lm, [sample])
        assert compressed["per_clip"][0]["cache_bytes"] == 12*4*sum(ranks.values())
        assert compressed["mean_teacher_kl"] > 0
    finally:
        lm.close()
