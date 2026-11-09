# Qwen runtime amendment, November 9, 2026

The eight-rank Qwen2.5-0.5B study stopped at its prospective runtime guard.
Four calibration documents took 29.2882 seconds, implying 947,531.6 seconds
(10.97 days) of calibration before evaluation. With the declared 50% runtime
margin it did not fit the November 17 cutoff. Preserve that forecast, original
configuration, native outcomes and failure logs. No Qwen compressed outcomes
were accepted. This revision is motivated by runtime, not selection of a
favorable compressed result.

Retain 128 C4 documents per seed, seeds 0/1/2, 1024-token sequences, all WT2
windows, full PIQA/ARC sets, FP32 CPU, model/data pins, numerical gates, and exact
equal-budget comparisons. Reduce candidate ranks from eight eighth-steps to
four quarter-steps: 25%, 50%, 75%, 100%. Use a new configuration and output path:
configs/research/qwen05_quartergrid_cpu.json and
results/research/qwen05-quartergrid-cpu. The original study remains incomplete.

This reduces reduced-rank trials from 336 to 144 per seed, or 432 across three
seeds. Linear extrapolation from the old profile gives about 4.72 days before
the 50% margin; rerun the existing timing/deadline check before calibration.
Do not relax the bound if that new check fails. November 17 remains the cutoff
to leave time for evaluations and reporting before November 20.

The 25% budget now forces all units to their minimum rank, so that endpoint
cannot compare allocation decisions. The 50% and 75% budgets remain comparisons.
The completed OPT study used the finer grid; do not pool studies or describe
this as an identical-grid architectural replication.

Reuse only the original native metric artifact and source factors. The helper
must verify original manifest/config agreement and reject any configuration
change except rank_fractions/output. Native scores do not depend on the candidate
rank grid. Record the original metric path and byte hash, rather than pretending
these are new native measurements. Rerun numerical verification for the new run.
