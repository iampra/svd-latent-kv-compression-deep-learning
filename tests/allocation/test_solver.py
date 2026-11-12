import itertools
import random

import pytest

from allocation import RankOption, allocate, energy_options, uniform_ranks
from allocation.sensitivity import measure_sensitivity
from protocol import latent_bytes, ranks_from_units
from schemas import ExperimentConfig


def test_solver_matches_exhaustive_search_with_nonmonotonic_curves():
    rng = random.Random(11)
    for _ in range(40):
        options = {f"L{i:02d}_k": [RankOption(r, r * (i + 1) * 4, rng.uniform(-1, 2))
                                   for r in (1, 2, 4)] for i in range(4)}
        budget = rng.randint(40, 160)
        feasible = [(sum(o.damage for o in combo), sum(o.cost_bytes for o in combo), tuple(o.rank for o in combo))
                    for combo in itertools.product(*options.values()) if sum(o.cost_bytes for o in combo) <= budget]
        expected = min(feasible)
        solution = allocate(options, budget)
        assert solution.objective == pytest.approx(expected[0])
        assert solution.cost_bytes == expected[1]
        assert tuple(solution.ranks.values()) == expected[2]


def test_energy_can_prefer_v_without_hardcoding_asymmetry():
    choices = {"L00_k": [1, 2], "L00_v": [1, 2]}
    options = energy_options({"L00_k": [10, 1], "L00_v": [10, 9]}, choices, 8)
    solution = allocate(options, 24)
    assert solution.rank_map() == {0: {"k": 1, "v": 2}}
    assert solution.cost_bytes == 24


def test_ties_prefer_lower_bytes_and_stable_ranks():
    solution = allocate({"L00_k": [RankOption(2, 16, 0), RankOption(1, 8, 0)]}, 16)
    assert solution.ranks == {"L00_k": 1}
    assert solution.cost_bytes == 8


def test_infeasible_and_invalid_inputs():
    with pytest.raises(ValueError, match="Infeasible"):
        allocate({"L00_k": [RankOption(1, 16, 1)]}, 15)
    with pytest.raises(ValueError, match="duplicate"):
        allocate({"L00_k": [RankOption(1, 16, 1), RankOption(1, 32, 0)]}, 32)
    with pytest.raises(ValueError, match="finite"):
        RankOption(1, 4, float("nan"))
    with pytest.raises(ValueError, match="descending"):
        energy_options({"L00_k": [1, 2]}, {"L00_k": [1]}, 4)


def test_sensitivity_changes_only_one_unit_and_reuses_control():
    calls = []
    def evaluate(ranks):
        calls.append(dict(ranks))
        return 10 + (2 - ranks["L00_k"]) + 3 * (2 - ranks["L00_v"])
    baseline, options = measure_sensitivity({"L00_k": [1, 2], "L00_v": [1, 2]}, evaluate, 8)
    assert baseline == 10
    assert len(calls) == 3
    assert all(sum(r < 2 for r in call.values()) <= 1 for call in calls)
    assert options["L00_v"][0].damage == 3
    assert allocate(options, 24).ranks == {"L00_k": 1, "L00_v": 2}


def test_budget_and_config_validation():
    ranks = ranks_from_units({"L00_k": 3, "L00_v": 5})
    assert latent_bytes(ranks, 7, batch_size=2, element_size=2) == 224
    with pytest.raises(ValueError, match="both K and V"):
        ranks_from_units({"L00_k": 2})
    assert uniform_ranks({"L00_k": [2, 4, 6, 8]}, 0.75) == {"L00_k": 6}
    with pytest.raises(ValueError, match="immutable"):
        ExperimentConfig("meta-llama/Llama-3.2-1B", "main")
    for path in ("configs/llama/1b.json", "configs/llama/3b.json"):
        config = ExperimentConfig.load(path)
        assert config.sequence_length == 1024
        assert config.seeds == (0, 1, 2)
