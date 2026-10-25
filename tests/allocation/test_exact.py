import itertools
import random

import pytest

from allocation import RankOption, allocate


def test_equality_solver_matches_exhaustive_with_negative_nonmonotonic_losses():
    rng = random.Random(91)
    for _ in range(40):
        options = {str(i): [RankOption(r, r * (i + 1) * 4, rng.uniform(-1, 1))
                            for r in (1, 2, 4)] for i in range(4)}
        target = sum(rng.choice(rows).cost_bytes for rows in options.values())
        combos = [combo for combo in itertools.product(*options.values())
                  if sum(o.cost_bytes for o in combo) == target]
        expected = min((sum(o.damage for o in c), tuple(o.rank for o in c)) for c in combos)
        got = allocate(options, target, exact=True)
        assert got.cost_bytes == target
        assert got.objective == pytest.approx(expected[0])
        assert tuple(got.ranks.values()) == expected[1]


def test_equality_does_not_prune_cheaper_states_or_silently_underfill():
    options = {"a": [RankOption(1, 4, 0), RankOption(2, 8, 1)],
               "b": [RankOption(1, 4, 0), RankOption(2, 8, 1)]}
    assert allocate(options, 12).cost_bytes == 8
    assert allocate(options, 12, exact=True).cost_bytes == 12
    with pytest.raises(ValueError, match="unreachable"):
        allocate(options, 11, exact=True)
