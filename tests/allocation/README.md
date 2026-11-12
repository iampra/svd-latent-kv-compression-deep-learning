# Allocation validation

Run `python -m pytest tests/allocation -q`. The solver is checked against exhaustive
search over randomized small problems, including unequal byte costs, negative
and nonmonotonic damage curves. Tests also cover deterministic ties, infeasible
budgets, energy asymmetry, one-unit sensitivity controls, exact byte formulas,
uniform grids and pinned configuration validation. These tests need no Torch/GPU.
