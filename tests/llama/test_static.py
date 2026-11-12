import copy
import gc
import weakref

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM, LlamaConfig, LlamaForCausalLM

from adapters.latent_lm import LatentLM
from adapters.static_latent import StaticLatentLM, tensor_payload, load_bundle
from runner.llama import factorize_model


def fixture(family="qwen2"):
    torch.set_num_threads(1)
    torch.manual_seed(25)
    config_class,model_class=(Qwen2Config,Qwen2ForCausalLM) if family=="qwen2" else (LlamaConfig,LlamaForCausalLM)
    cfg = config_class(vocab_size=64, hidden_size=32, intermediate_size=48,
        num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,tie_word_embeddings=True)
    cfg._attn_implementation = "eager"
    return model_class(cfg).eval()


@pytest.mark.parametrize("fraction", [1., .5])
@pytest.mark.parametrize("family", ["qwen2","llama"])
def test_static_matches_reversible_decode_and_releases_storage(fraction,family):
    model = fixture(family)
    static_model = copy.deepcopy(model)
    factors, _ = factorize_model(model)
    ranks = {f"L{i:02d}_{u}": int(len(t[1])*fraction) for i, kv in factors.items() for u, t in kv.items()}
    old = weakref.ref(static_model.model.layers[0].self_attn.k_proj.weight)
    source = weakref.ref(factors[0]["k"][2])
    lm = LatentLM(model, factors)
    lm.set_ranks(ranks)
    ids = torch.randint(0, 64, (1, 13))
    ref = torch.cat([lm.step(ids[:, :8]), lm.step(ids[:, 8:])], 1)
    deployed = StaticLatentLM(static_model, ranks, factors)
    result = torch.cat([deployed.step(ids[:, :8]), deployed.step(ids[:, 8:])], 1)
    torch.testing.assert_close(result, ref, atol=1e-5, rtol=1e-5)
    assert deployed.cache_bytes() == lm.cache_bytes()
    lm.close()
    del lm, factors
    gc.collect()
    assert old() is None and source() is None
    assert not any("k_proj.weight" in key or "v_proj.weight" in key for key in static_model.state_dict())
    for layer in static_model.model.layers:
        for kind in ("k", "v"):
            for suffix in ("up", "down"):
                t = getattr(layer.self_attn, kind+"_"+suffix)
                assert t.untyped_storage().nbytes() == t.numel()*t.element_size()
    deployed.reset()
    torch.testing.assert_close(deployed.step(ids), result, atol=1e-5, rtol=1e-5)


def test_direct_bundle_load_roundtrip(tmp_path):
    import json
    model = fixture()
    factors, _ = factorize_model(model)
    ranks = {f"L{i:02d}_{u}": len(t[1])//2 for i, kv in factors.items() for u, t in kv.items()}
    lm = StaticLatentLM(model, ranks, factors)
    state = model.state_dict()
    selected = {k:v for k,v in state.items() if k.endswith(("k_up", "k_down", "v_up", "v_down"))}
    common = {k:v for k,v in state.items() if k not in selected}
    torch.save(common, tmp_path/"common.pt")
    torch.save(selected, tmp_path/"half.pt")
    (tmp_path/"manifest.json").write_text(json.dumps({"model_config":model.config.to_dict(),
        "conditions":{"half":{"kind":"static","ranks":ranks,"weights_file":"half.pt"}}}),encoding="utf-8")
    loaded, _ = load_bundle(tmp_path,"half")
    other = StaticLatentLM(loaded,ranks,already_installed=True)
    ids = torch.randint(0,64,(1,11))
    torch.testing.assert_close(lm.step(ids),other.step(ids),atol=0,rtol=0)
    assert tensor_payload(model) == tensor_payload(loaded)


def test_invalid_static_request_does_not_mutate_model():
    model=fixture()
    factors,_=factorize_model(model)
    original=model.model.layers[0].self_attn
    with pytest.raises(ValueError):StaticLatentLM(model,{"L00_k":4,"L00_v":4},factors)
    assert model.model.layers[0].self_attn is original
    ranks={f"L{i:02d}_{u}":len(t[1]) for i,kv in factors.items() for u,t in kv.items()}
    U,S,Vh=factors[0]["k"]
    factors[0]["k"]=(U[:,:8],S[:8],Vh[:8])
    with pytest.raises(ValueError):StaticLatentLM(model,ranks,factors)
    assert model.model.layers[0].self_attn is original
