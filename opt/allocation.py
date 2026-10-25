"""Rank allocation under a cache budget: one exact solver, three objectives.

Each K or V unit picks one rank from its grid. Cache bytes are proportional to the sum of
ranks, so the budget is a target rank sum. The solver uses dynamic programming over rank
sums with an *equality* target: energy, loss-aware and uniform allocations therefore hold
exactly the same cache bytes. The target is fraction x (sum of full ranks), lowered to the
nearest reachable sum if needed (recorded as slack).
"""
import itertools
import math
from functools import reduce

from opt.svd import UNITS, discarded_energy

TIE_EPS = 1e-12


def unit_list(grids):
    return [(i, u) for i in range(len(grids)) for u in UNITS]


def solve(options, costs, target):
    """options[j]: objective per choice of unit j; costs[j]: rank per choice. Exact sum == target.

    Returns (choice index per unit, objective). Deterministic: candidates are scanned in
    ascending-rank order and only a strictly better objective replaces the incumbent.
    """
    g = reduce(math.gcd, [c for cs in costs for c in cs] + [target])
    best = {0: (0.0, ())}
    for obj, cost in zip(options, costs):
        nxt = {}
        for s, (val, path) in best.items():
            for idx, (o, c) in enumerate(zip(obj, cost)):
                s2 = s + c // g
                if s2 > target // g:
                    continue
                cand = val + o
                if s2 not in nxt or cand < nxt[s2][0] - TIE_EPS:
                    nxt[s2] = (cand, path + (idx,))
        best = nxt
    if target // g not in best:
        raise ValueError(f"rank sum {target} unreachable")
    val, path = best[target // g]
    return list(path), val


def solve_exhaustive(options, costs, target):
    best = None
    for path in itertools.product(*[range(len(c)) for c in costs]):
        if sum(costs[j][p] for j, p in enumerate(path)) != target:
            continue
        val = sum(options[j][p] for j, p in enumerate(path))
        if best is None or val < best[1] - TIE_EPS:
            best = (list(path), val)
    return best


def feasible_target(grids, frac):
    costs = [grids[i][u] for i, u in unit_list(grids)]
    full = sum(c[-1] for c in costs)
    want = int(math.floor(frac * full + 1e-9))
    reach = {0}
    for c in costs:
        reach = {s + r for s in reach for r in c if s + r <= want}
    return max(reach), want, full


def energy_objective(factors, grids):
    return {(i, u): [discarded_energy(factors[i][u][1], r) for r in grids[i][u]] for i, u in unit_list(grids)}


def loss_objective(sensitivity_rows, grids):
    """Measured NLL increase per (unit, rank); full rank costs 0. Negative deltas are kept."""
    d = {(r["layer"], r["unit"], r["rank"]): r["delta_nll"] for r in sensitivity_rows}
    return {(i, u): [0.0 if r == grids[i][u][-1] else d[(i, u, r)] for r in grids[i][u]]
            for i, u in unit_list(grids)}


def uniform_objective(grids, frac):
    """Distance from the same retained fraction in every unit; the solver fixes rounding."""
    return {(i, u): [(r / grids[i][u][-1] - frac) ** 2 for r in grids[i][u]] for i, u in unit_list(grids)}


def allocate(method, grids, frac, objective):
    target, want, full = feasible_target(grids, frac)
    units = unit_list(grids)
    path, val = solve([objective[k] for k in units], [grids[i][u] for i, u in units], target)
    ranks = [{} for _ in grids]
    for (i, u), p in zip(units, path):
        ranks[i][u] = grids[i][u][p]
    return {
        "method": method, "budget_frac": frac, "objective": val, "ranks": ranks,
        "rank_sum": target, "rank_sum_requested": want, "rank_sum_full": full,
        "rank_slack": want - target, "actual_frac": target / full,
    }
