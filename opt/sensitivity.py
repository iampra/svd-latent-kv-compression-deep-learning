"""Single-unit rank sensitivity for loss-aware allocation.

For every K/V unit and every reduced rank: all other units at full rank, measure mean
next-token NLL on the calibration sequences, and record the increase over the all-full-rank
latent model. Rows are appended to a CSV as they finish, so an interrupted sweep resumes.
"""
import csv
import time
from pathlib import Path

from evaluation.nll import mean_nll
from opt.allocation import unit_list
from opt.lm import full_ranks

FIELDS = ["seed", "layer", "unit", "rank", "max_rank", "baseline_nll", "trial_nll", "delta_nll",
          "n_tokens", "seconds"]


def read_rows(path):
    if not Path(path).exists():
        return []
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("seed", "layer", "rank", "max_rank", "n_tokens"):
            r[k] = int(r[k])
        for k in ("baseline_nll", "trial_nll", "delta_nll", "seconds"):
            r[k] = float(r[k])
    return rows


def measure(lm, seqs, grids, seed, path, chunk_size, log=print):
    full = full_ranks(grids)
    done = {(r["layer"], r["unit"], r["rank"]) for r in read_rows(path)}
    lm.set_ranks(full)
    base = mean_nll(lm, seqs, chunk_size)["mean_nll"]
    new = not Path(path).exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for i, u in unit_list(grids):
            for r in grids[i][u][:-1]:
                if (i, u, r) in done:
                    continue
                trial = [dict(x) for x in full]
                trial[i][u] = r
                lm.set_ranks(trial)
                t0 = time.time()
                res = mean_nll(lm, seqs, chunk_size)
                w.writerow({"seed": seed, "layer": i, "unit": u, "rank": r, "max_rank": grids[i][u][-1],
                            "baseline_nll": base, "trial_nll": res["mean_nll"],
                            "delta_nll": res["mean_nll"] - base, "n_tokens": res["n_tokens"],
                            "seconds": time.time() - t0})
                f.flush()
                log(f"seed {seed} layer {i} {u} rank {r}: delta {res['mean_nll'] - base:+.5f}")
    lm.set_ranks(full)
    return read_rows(path)
