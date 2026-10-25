"""Exact multiple-choice knapsack on a discrete rank grid.

    Minimize sum(unit damage at selected rank), subject to total cache bytes
    <= budget, selecting exactly one rank for every layer/K-or-V unit.

The same solver handles energy and measured calibration-loss damage. There is
no assumption of monotonicity or diminishing returns in the measured curves.
"""

from dataclasses import dataclass
from functools import reduce
from math import gcd, isfinite


@dataclass(frozen=True)
class RankOption:
    rank: int
    cost_bytes: int
    damage: float

    def __post_init__(self):
        if type(self.rank) is not int or self.rank < 1:
            raise ValueError("rank must be a positive integer")
        if type(self.cost_bytes) is not int or self.cost_bytes < 1:
            raise ValueError("cost_bytes must be a positive integer")
        if not isfinite(self.damage):
            raise ValueError("damage must be finite")


@dataclass(frozen=True)
class Allocation:
    ranks: dict
    cost_bytes: int
    budget_bytes: int
    objective: float

    def rank_map(self):
        result = {}
        for unit, rank in self.ranks.items():
            layer, kind = unit.rsplit("_", 1)
            result.setdefault(int(layer.removeprefix("L")), {})[kind] = rank
        return result

    def to_dict(self):
        return {"ranks": self.rank_map(), "cost_bytes": self.cost_bytes,
                "budget_bytes": self.budget_bytes, "unused_bytes": self.budget_bytes - self.cost_bytes,
                "objective": self.objective}


def allocate(options, budget_bytes, exact=False):
    """Return a deterministic global optimum of the additive surrogate.

    Ties prefer fewer bytes, then lexicographically smaller rank tuples.
    Costs are reduced by their GCD, and dominated DP states are discarded.
    This is exact for the supplied grid, not for interactions between units.
    """
    if type(budget_bytes) is not int or budget_bytes < 0 or not options:
        raise ValueError("Supply nonempty options and a nonnegative integer budget")
    units = sorted(options)
    choices = []
    for unit in units:
        rows = sorted(options[unit], key=lambda x: x.rank)
        if not rows or len({o.rank for o in rows}) != len(rows):
            raise ValueError(f"Missing or duplicate ranks for {unit}")
        choices.append(rows)
    minimum = sum(min(o.cost_bytes for o in rows) for rows in choices)
    if minimum > budget_bytes:
        raise ValueError(f"Infeasible budget {budget_bytes}; minimum is {minimum} bytes")
    divisor = reduce(gcd, (o.cost_bytes for rows in choices for o in rows))
    if exact and budget_bytes % divisor:
        raise ValueError("Exact budget is unreachable on this rank grid")
    capacity = budget_bytes // divisor
    suffix_min = [0] * (len(choices) + 1)
    for i in range(len(choices) - 1, -1, -1):
        suffix_min[i] = suffix_min[i + 1] + min(o.cost_bytes // divisor for o in choices[i])
    states = {0: (0.0, ())}
    for i, rows in enumerate(choices):
        next_states = {}
        for cost, (damage, path) in states.items():
            for o in rows:
                new_cost = cost + o.cost_bytes // divisor
                if new_cost + suffix_min[i + 1] > capacity:
                    continue
                candidate = (damage + o.damage, path + (o.rank,))
                if new_cost not in next_states or candidate < next_states[new_cost]:
                    next_states[new_cost] = candidate
        # Such dominance only applies to a cap, not an equality constraint:
        # spending additional bytes may be mandatory under exact matching.
        if exact:
            states = next_states
            continue
        # A cheaper state with <= damage dominates a more expensive one.
        states = {}
        best_damage = float("inf")
        for cost in sorted(next_states):
            if next_states[cost][0] < best_damage:
                states[cost] = next_states[cost]
                best_damage = next_states[cost][0]
    if exact:
        if capacity not in states:
            raise ValueError("Exact budget is unreachable on this rank grid")
        cost, (damage, path) = capacity, states[capacity]
    else:
        cost, (damage, path) = min(states.items(), key=lambda x: (x[1][0], x[0], x[1][1]))
    return Allocation(dict(zip(units, path)), cost * divisor, budget_bytes, damage)


def energy_options(spectra, candidates, bytes_per_rank):
    """Normalized discarded squared-singular-value energy, separately per unit.

    spectra and candidates use IDs such as 'L00_k'. bytes_per_rank may be one
    integer or a per-unit mapping; it includes batch, tokens and latent dtype.
    """
    result = {}
    if set(spectra) != set(candidates):
        raise ValueError("Spectra and rank candidates must contain the same units")
    for unit, singular in spectra.items():
        singular = [float(s) for s in singular]
        if not singular or any(not isfinite(s) or s < 0 for s in singular):
            raise ValueError(f"Invalid singular values for {unit}")
        if any(a < b for a, b in zip(singular, singular[1:])):
            raise ValueError("Singular values must be sorted in descending order")
        total = sum(s * s for s in singular)
        unit_bytes = bytes_per_rank if isinstance(bytes_per_rank, int) else bytes_per_rank[unit]
        rows = []
        for rank in candidates[unit]:
            if type(rank) is not int or not 1 <= rank <= len(singular):
                raise ValueError(f"Invalid candidate rank for {unit}: {rank}")
            damage = sum(s * s for s in singular[rank:]) / total if total else 0.0
            rows.append(RankOption(rank, rank * unit_bytes, damage))
        result[unit] = rows
    return result


def uniform_ranks(candidates, fraction):
    """Largest available rank <= fraction * full rank in each unit.

    Unlike allocate(), this deliberately shares the same retained fraction.
    Raise when the fraction lies below any unit's minimum candidate rank.
    """
    if not isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    result = {}
    for unit, ranks in candidates.items():
        available = [r for r in ranks if r <= fraction * max(ranks) + 1e-9]
        if not available:
            raise ValueError(f"No uniform candidate fits fraction {fraction} for {unit}")
        result[unit] = max(available)
    return result
