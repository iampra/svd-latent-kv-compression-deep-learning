"""One-unit-at-a-time loss sensitivity, with a callback supplied by each family."""

from .solver import RankOption


def measure_sensitivity(candidates, evaluate, bytes_per_rank):
    """Measure delta NLL from full rank on the caller's calibration split.

    evaluate(rank_map_by_unit) must reset cache for every independent sequence.
    Full-rank controls are reused, and negative deltas are kept as observations.
    Final mixed allocations must be evaluated separately; loss deltas are an
    additive surrogate and do not model interactions between compressed units.
    """
    full = {unit: max(ranks) for unit, ranks in candidates.items()}
    baseline = float(evaluate(dict(full)))
    result = {}
    for unit in sorted(candidates):
        result[unit] = []
        unit_bytes = bytes_per_rank if isinstance(bytes_per_rank, int) else bytes_per_rank[unit]
        for rank in sorted(set(candidates[unit])):
            if rank == full[unit]:
                loss = baseline
            else:
                trial = dict(full)
                trial[unit] = rank
                loss = float(evaluate(trial))
            result[unit].append(RankOption(rank, rank * unit_bytes, loss - baseline))
    return baseline, result
