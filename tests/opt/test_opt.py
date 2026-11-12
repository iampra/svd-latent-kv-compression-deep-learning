import random
import sys
from pathlib import Path

import pytest
import torch
from transformers import OPTConfig, OPTForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluation import memory, nll
from evaluation.lm import HFCachedLM
from opt import allocation, svd
from opt.lm import OPTLatentLM, full_ranks

VOCAB, D, L = 97, 32, 2


def make_model():
    torch.manual_seed(0)
    cfg = OPTConfig(vocab_size=VOCAB, hidden_size=D, ffn_dim=64, num_hidden_layers=L, num_attention_heads=4,
                    max_position_embeddings=128, word_embed_proj_dim=D)
    m = OPTForCausalLM(cfg).eval()
    with torch.no_grad():  # HF zero-inits biases; make them matter
        for layer in m.model.decoder.layers:
            for p in ("k_proj", "v_proj"):
                getattr(layer.self_attn, p).bias.normal_(0, 0.5)
    return m


@pytest.fixture
def setup():
    m = make_model()
    f = svd.factorize_model(m)
    g = svd.rank_grids(f)
    return m, f, g


@pytest.fixture(scope="module")
def ids():
    torch.manual_seed(1)
    return torch.randint(3, VOCAB, (40,))


def ref_logprobs(model, ids):
    return nll.token_logprobs(HFCachedLM(model), ids, 1000)


@pytest.mark.parametrize("chunk", [1, 5, 40])
def test_full_rank_matches_stock_opt(setup, ids, chunk):
    m, f, g = setup
    ref = ref_logprobs(m, ids)
    lm = OPTLatentLM(m, f, full_ranks(g))
    torch.testing.assert_close(nll.token_logprobs(lm, ids, chunk), ref, atol=1e-4, rtol=1e-4)


def test_prefill_then_token_decode_matches_oneshot(setup, ids):
    m, f, g = setup
    with torch.no_grad():
        ref = m(input_ids=ids[None]).logits[0]
    lm = OPTLatentLM(m, f, full_ranks(g))
    parts = [lm.step(ids[None, :25])[0]] + [lm.step(ids[None, t:t + 1])[0] for t in range(25, 40)]
    torch.testing.assert_close(torch.cat(parts), ref, atol=1e-4, rtol=1e-4)


def test_reduced_rank_changes_output_and_stores_only_latents(setup, ids):
    m, f, g = setup
    full = ref_logprobs(m, ids)
    ranks = [{"k": 8, "v": 16}, {"k": 12, "v": 4}]
    lm = OPTLatentLM(m, f, ranks)
    assert not torch.allclose(nll.token_logprobs(lm, ids, 8), full, atol=1e-3)
    lm.step(ids[None, :23])
    r = memory.reconcile(lm, ranks, 23, 4)
    assert r["match"], r
    assert memory.find_full_history(m, 23, D) == []
    # the stock cache does keep full history, so the detector is live
    ref = HFCachedLM(m)
    lm.uninstall()
    ref.step(ids[None, :23])
    assert len(memory.find_full_history(m, 23, D)) >= 2 * L


def test_resident_full_bases_are_not_nominal_truncated_storage(setup):
    m, f, g = setup
    half = [{"k": D//2, "v": D//2} for _ in range(L)]
    lm = OPTLatentLM(m, f, half)
    resident = lm.prepared_basis_bytes()
    assert resident == 2*L*2*D*D*4  # two K/V units, up/down, FP32
    assert resident == 2*memory.factor_bytes(f, half, 4)
    lm.set_ranks([{"k": D//4, "v": D//4} for _ in range(L)])
    assert lm.prepared_basis_bytes() == resident
    lm.uninstall()
    assert lm.prepared_basis_bytes() == 0


def test_reset_and_uninstall_restore(setup, ids):
    m, f, g = setup
    with torch.no_grad():
        before = m(input_ids=ids[None]).logits
    lm = OPTLatentLM(m, f, [{"k": 8, "v": 8}] * L)
    a = nll.token_logprobs(lm, ids, 7)
    lm.step(ids[None, :11])
    torch.testing.assert_close(nll.token_logprobs(lm, ids, 7), a)
    lm.uninstall()
    with torch.no_grad():
        assert torch.equal(m(input_ids=ids[None]).logits, before)


def test_rank_grid_and_energy():
    assert svd.candidate_ranks(2048, 2048) == [256, 512, 768, 1024, 1280, 1536, 1792, 2048]
    S = torch.tensor([4.0, 2.0, 1.0, 1.0])
    assert svd.discarded_energy(S, 4) == 0.0
    assert svd.discarded_energy(S, 2) == pytest.approx(2 / 22)


@pytest.mark.parametrize("trial", range(20))
def test_solver_matches_exhaustive(trial):
    rnd = random.Random(trial)
    n = rnd.randint(2, 5)
    costs = [sorted(rnd.sample([1, 2, 3, 4, 5, 6], 3)) for _ in range(n)]
    options = [[rnd.uniform(-1, 1) for _ in c] for c in costs]
    target = sum(rnd.choice(c) for c in costs)
    path, val = allocation.solve(options, costs, target)
    assert sum(costs[j][p] for j, p in enumerate(path)) == target
    _, best = allocation.solve_exhaustive(options, costs, target)
    assert val == pytest.approx(best)


def test_all_methods_hit_identical_bytes(setup):
    m, f, g = setup
    fake_rows = [{"layer": i, "unit": u, "rank": r, "delta_nll": random.Random(i * 7 + r).uniform(-0.01, 1)}
                 for i, u in allocation.unit_list(g) for r in g[i][u][:-1]]
    for frac in (0.75, 0.5, 0.25):
        objs = {"energy": allocation.energy_objective(f, g), "loss": allocation.loss_objective(fake_rows, g),
                "uniform": allocation.uniform_objective(g, frac)}
        allocs = {k: allocation.allocate(k, g, frac, o) for k, o in objs.items()}
        sums = {sum(r["k"] + r["v"] for r in a["ranks"]) for a in allocs.values()}
        assert sums == {int(frac * 4 * D)}
        assert all(r == {"k": int(frac * D), "v": int(frac * D)} for r in allocs["uniform"]["ranks"])
