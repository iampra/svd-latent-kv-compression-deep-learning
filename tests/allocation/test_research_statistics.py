import pytest

from research.common import paired_interval


def test_paired_effect_has_signed_direction_and_reproducible_interval():
    result = paired_interval([1, 2, 3], [0.5, 1.5, 2.5], repetitions=100)
    assert result["mean_delta_nll"] == -0.5
    assert result["descriptive_bootstrap_95"] == [-0.5, -0.5]
    assert result == paired_interval([1, 2, 3], [0.5, 1.5, 2.5], repetitions=100)
    with pytest.raises(ValueError):
        paired_interval([1, 2], [1])
