# analysis

| Script | What it does |
|---|---|
| `opt_report.py` | Figures (`spectra`, `quality`, `allocation`, `sensitivity`) and `tables.md` for each finished OPT run in `results/opt/<tag>/`; with two or more finished runs also `results/opt/figures/compare.png` and `results/opt/compare.md`. Reads result files only (no GPU). |

```bash
python -m analysis.opt_report                    # every finished OPT tag
python -m analysis.opt_report --tags opt-1p3b    # one tag
```

`opt_results.ipynb` (repo root) is the notebook view of the same thing: run status, results tables, all figures inline, verification, and the cross-checkpoint comparison once two runs have finished. It imports from `opt_report.py`; Restart & Run All to refresh. It needs `ipykernel` in `.venv`.
