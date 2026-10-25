# Shared allocation (Member 2)

`RankOption(rank, cost_bytes, damage)` describes one discrete choice for one
unit (`L00_k`, `L00_v`, ...). `allocate(options, budget_bytes)` solves the exact
multiple-choice knapsack: choose one option per unit, minimize summed damage,
stay within the byte cap. Dynamic programming uses cost GCD reduction and
dominated-state pruning. Nonmonotonic curves and negative measured deltas are
allowed. Infeasible budgets fail explicitly. Equal objectives prefer fewer bytes,
then lexicographically smaller rank assignments.

`energy_options(spectra, candidates, bytes_per_rank)` uses normalized discarded
squared-singular-value energy per projection. `measure_sensitivity` in
`sensitivity.py` accepts an evaluator callback and measures each unit/rank with
all other units held at full rank. It subtracts the full-rank compressed control,
not the native uncompressed model, to isolate truncation sensitivity. The same
solver and rank grid serve both signals. Neither K nor V receives a built-in
preference; their relative importance must come from measurements.

The additive loss surrogate does not capture interactions between units. Always
measure the final joint allocation on separate evaluation data. An optimal
surrogate solution is not a claim of optimal model perplexity.

Member 1 and Member 3 can call these functions independently of the Llama
adapter. The callback accepts a flat `{unit_id: rank}` mapping; use
`protocol.ranks_from_units` to convert to the adapter format. Reset cache for
every independent calibration sequence.
