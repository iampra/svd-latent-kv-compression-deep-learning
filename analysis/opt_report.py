"""Figures and tables for the OPT runs, built from results/opt/<tag>/ only (no GPU, no model).

    python -m analysis.opt_report                      # every finished tag under results/opt/
    python -m analysis.opt_report --tags opt-1p3b      # one tag

Per tag it writes results/opt/<tag>/figures/{spectra,quality,allocation,sensitivity}.png and
results/opt/<tag>/tables.md. With two or more finished tags it also writes
results/opt/figures/compare.png and results/opt/compare.md.
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib

if __name__ == "__main__":
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "opt"

# Reference palette (categorical slots 1-3 validate all-pairs); text never wears series colour.
SURFACE, INK, INK_2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1"
METHOD_COLOR = {"uniform": "#2a78d6", "energy": "#eb6834", "loss": "#1baf7a"}
METHOD_LABEL = {"uniform": "uniform", "energy": "energy", "loss": "loss-aware"}
METHOD_MARKER = {"uniform": "o", "energy": "s", "loss": "D"}
UNIT_COLOR = {"k": "#2a78d6", "v": "#eb6834"}
METHODS = ["uniform", "energy", "loss"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 11, "axes.labelsize": 9, "xtick.color": INK_2, "ytick.color": INK_2,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "legend.frameon": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2,
})


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def read_json(path):
    return json.loads(Path(path).read_text())


def is_finished(tag_dir):
    return (tag_dir / "summary.csv").exists()


def run_status(tag):
    """Progress of a tag from its files alone, so it works while opt.run is still going."""
    d = RESULTS / tag
    status = {"tag": tag, "stage": "not started"}
    if not (d / "manifest.json").exists():
        return status
    m = read_json(d / "manifest.json")
    n_layers, seeds, budgets = m["config"]["num_hidden_layers"], m["settings"]["seeds"], m["settings"]["budgets"]
    status["stage"] = "factors"
    if (d / "factors.json").exists():
        status["stage"] = "verify"
        grid = read_json(d / "factors.json")["rank_grid"]
        trials = n_layers * (len(grid["k"]) - 1 + len(grid["v"]) - 1)
    if (d / "verification.json").exists():
        status["stage"] = "sensitivity"
        status["verification"] = "PASS" if read_json(d / "verification.json")["all_pass"] else "FAIL"
        for s in seeds:
            p = d / f"sensitivity_seed{s}.csv"
            done = len(read_csv(p)) if p.exists() else 0
            status[f"sensitivity seed {s}"] = f"{done}/{trials}"
    n_cond = 2 + 2 * len(budgets) + len(budgets) * len(seeds)
    n_done = len(list((d / "metrics").glob("*.json"))) if (d / "metrics").exists() else 0
    if (d / "allocations").exists():
        status["stage"] = "evaluate"
    status["conditions evaluated"] = f"{n_done}/{n_cond}"
    if is_finished(d):
        status["stage"] = "done"
    return status


class Run:
    """Everything one finished tag left on disk."""

    def __init__(self, tag):
        self.tag = tag
        self.dir = RESULTS / tag
        self.manifest = read_json(self.dir / "manifest.json")
        self.factors = read_json(self.dir / "factors.json")
        self.verification = read_json(self.dir / "verification.json")
        self.summary = read_csv(self.dir / "summary.csv")
        self.energy_vs_loss = read_csv(self.dir / "energy_vs_loss.csv")
        self.n_layers = self.manifest["config"]["num_hidden_layers"]
        self.d = self.manifest["config"]["hidden_size"]
        self.budgets = sorted(self.manifest["settings"]["budgets"], reverse=True)
        self.seeds = self.manifest["settings"]["seeds"]
        self.label = self.manifest["model_id"].split("/")[-1]

    def row(self, condition):
        return next(r for r in self.summary if r["condition"] == condition)

    def metric(self, condition, key):
        return float(self.row(condition)[key])

    def conditions(self, method, budget):
        if method == "loss":
            return [f"loss_b{round(budget * 100)}_seed{s}" for s in self.seeds]
        return [f"{method}_b{round(budget * 100)}"]

    def stat(self, method, budget, key):
        vals = [self.metric(c, key) for c in self.conditions(method, budget)]
        return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))

    def allocation(self, condition):
        return read_json(self.dir / "allocations" / f"{condition}.json")

    def ranks(self, method, budget):
        """Per-layer K and V ranks, averaged over seeds for loss-aware. Shape [n_layers, 2]."""
        arrs = []
        for c in self.conditions(method, budget):
            a = self.allocation(c)
            arrs.append([[r["k"], r["v"]] for r in a["ranks"]])
        return np.mean(np.array(arrs, dtype=float), axis=0)

    def spectra(self):
        out = {}
        for r in read_csv(self.dir / "spectra.csv"):
            out.setdefault((int(r["layer"]), r["unit"]), []).append((int(r["index"]), float(r["sigma"])))
        return {k: np.array([s for _, s in sorted(v)]) for k, v in out.items()}

    def sensitivity(self):
        """Mean delta-NLL over seeds, keyed by (layer, unit, rank)."""
        acc = {}
        for s in self.seeds:
            for r in read_csv(self.dir / f"sensitivity_seed{s}.csv"):
                acc.setdefault((int(r["layer"]), r["unit"], int(r["rank"])), []).append(float(r["delta_nll"]))
        return {k: float(np.mean(v)) for k, v in acc.items()}


def save(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.relative_to(ROOT))


def fig_spectra(run):
    spec = run.spectra()
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    ax = axes[0]
    for (layer, unit), s in spec.items():
        ax.plot(np.arange(1, len(s) + 1) / len(s), s / s[0], color=UNIT_COLOR[unit], lw=0.8, alpha=0.35)
    ax.set_yscale("log")
    ax.set_xlabel("singular value index / d")
    ax.set_ylabel("σ_i / σ_1")
    ax.set_title("Normalised singular values (one line per layer)")

    ax = axes[1]
    for (layer, unit), s in spec.items():
        e = np.cumsum(s ** 2) / np.sum(s ** 2)
        ax.plot(np.arange(1, len(s) + 1) / len(s), e, color=UNIT_COLOR[unit], lw=0.8, alpha=0.35)
    ax.plot([0, 1], [0, 1], color=MUTED, lw=1, ls=":")
    for b in run.budgets:
        ax.axvline(b, color=MUTED, lw=0.8, ls="--")
    ax.set_xlabel("retained rank / d")
    ax.set_ylabel("energy retained  Σσ²")
    ax.set_title("Energy retained vs rank (dashed = budgets)")
    for a in axes:
        a.plot([], [], color=UNIT_COLOR["k"], label="K")
        a.plot([], [], color=UNIT_COLOR["v"], label="V")
        a.legend(loc="best")
    fig.suptitle(f"{run.label}: spectra of k_proj / v_proj ({run.n_layers} layers, d = {run.d})", color=INK)
    return fig


def fig_quality(run):
    panels = [("ppl", "WikiText-2 perplexity  (lower is better)"),
              ("piqa_acc", "PIQA accuracy"),
              ("arc_acc", "ARC-Easy accuracy")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    for ax, (key, title) in zip(axes, panels):
        base = run.metric("uncompressed", key)
        ax.axhline(base, color=MUTED, lw=1, ls="--")
        ax.annotate("uncompressed", (1.0, base), xytext=(-4, 4), textcoords="offset points",
                    ha="right", va="bottom", fontsize=8, color=INK_2)
        for m in METHODS:
            st = [run.stat(m, b, key) for b in run.budgets]
            mean = [x[0] for x in st]
            lo = [x[0] - x[1] for x in st]
            hi = [x[2] - x[0] for x in st]
            ax.errorbar(run.budgets, mean, yerr=[lo, hi] if m == "loss" else None,
                        color=METHOD_COLOR[m], marker=METHOD_MARKER[m], ms=6, capsize=3,
                        mec=SURFACE, mew=1.5, label=METHOD_LABEL[m])
        ax.set_xticks(run.budgets, [f"{round(b * 100)}%" for b in run.budgets])
        ax.set_xlim(min(run.budgets) - 0.05, 1.03)
        ax.set_xlabel("KV cache retained (fraction of full-rank bytes)")
        ax.set_title(title)
    axes[0].legend(loc="upper right")
    fig.suptitle(f"{run.label}: quality at matched cache bytes (loss-aware: mean, bars = min–max over "
                 f"{len(run.seeds)} calibration seeds)", color=INK)
    return fig


def fig_allocation(run):
    layers = np.arange(run.n_layers)
    fig, axes = plt.subplots(len(run.budgets), 2, figsize=(12, 2.6 * len(run.budgets)), sharex=True, sharey=True)
    for i, b in enumerate(run.budgets):
        for j, unit in enumerate(["k", "v"]):
            ax = axes[i, j]
            for m in METHODS:
                r = run.ranks(m, b)[:, j] / run.d
                ax.step(layers, r, where="mid", color=METHOD_COLOR[m], lw=1.8, label=METHOD_LABEL[m])
            ax.set_ylim(0, 1.05)
            ax.set_title(f"{unit.upper()} rank per layer — budget {round(b * 100)}%", fontsize=10)
            if j == 0:
                ax.set_ylabel("rank / d")
    for ax in axes[-1]:
        ax.set_xlabel("layer")
    axes[0, 0].legend(loc="lower right", ncol=3)
    fig.suptitle(f"{run.label}: where each allocator spends rank (loss-aware averaged over seeds)", color=INK)
    fig.tight_layout()
    return fig


def fig_sensitivity(run):
    sens = run.sensitivity()
    ranks = sorted({r for (_, _, r) in sens})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    vmin, vmax = -4, max(-1, np.ceil(np.log10(max(max(sens.values()), 1e-4))))
    for ax, unit in zip(axes, ["k", "v"]):
        grid = np.array([[sens.get((l, unit, r), np.nan) for r in ranks] for l in range(run.n_layers)])
        im = ax.imshow(np.log10(np.clip(grid, 10 ** vmin, None)), aspect="auto", origin="lower",
                       cmap="Blues", vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(ranks)), [f"{r / run.d:.3g}" for r in ranks])
        ax.set_xlabel("retained rank / d (this unit only; all others full rank)")
        ax.set_title(f"{unit.upper()}: ΔNLL from truncating one unit")
        ax.grid(False)
    axes[0].set_ylabel("layer")
    cb = fig.colorbar(im, ax=axes, shrink=0.9)
    cb.set_label(f"log10 ΔNLL (mean over seeds, clipped at 1e{vmin})")
    fig.suptitle(f"{run.label}: single-unit sensitivity on calibration data", color=INK)
    return fig


def fmt(x, nd=2):
    return f"{x:.{nd}f}"


def write(text, path):
    path.write_text(text)
    print("wrote", path.relative_to(ROOT))


FIGURES = {"spectra": fig_spectra, "quality": fig_quality, "allocation": fig_allocation,
           "sensitivity": fig_sensitivity}


def tables_md(run):
    base_ppl = run.metric("uncompressed", "ppl")
    lines = [f"# {run.label} tables", "",
             f"Generated by `python -m analysis.opt_report` from `results/opt/{run.tag}/`.", "",
             "## Quality at matched cache bytes", "",
             "Loss-aware is mean over seeds with [min, max]. PPL ratio = PPL / uncompressed PPL.", "",
             "| Budget | Method | WikiText-2 PPL | PPL ratio | PIQA acc | ARC-Easy acc | Cache MB @1024 tok |",
             "|---|---|---|---|---|---|---|"]
    for cond in ["uncompressed", "full_rank"]:
        r = run.row(cond)
        lines.append(f"| 100% | {cond.replace('_', ' ')} | {fmt(float(r['ppl']))} | "
                     f"{fmt(float(r['ppl']) / base_ppl, 3)} | {fmt(float(r['piqa_acc']), 3)} | "
                     f"{fmt(float(r['arc_acc']), 3)} | {int(r['cache_bytes']) / 2 ** 20:.0f} |")
    for b in run.budgets:
        for m in METHODS:
            p, plo, phi = run.stat(m, b, "ppl")
            pq = run.stat(m, b, "piqa_acc")[0]
            ar = run.stat(m, b, "arc_acc")[0]
            mb = run.metric(run.conditions(m, b)[0], "cache_bytes") / 2 ** 20
            rng = f" [{fmt(plo)}, {fmt(phi)}]" if m == "loss" else ""
            lines.append(f"| {round(b * 100)}% | {METHOD_LABEL[m]} | {fmt(p)}{rng} | {fmt(p / base_ppl, 3)} | "
                         f"{fmt(pq, 3)} | {fmt(ar, 3)} | {mb:.0f} |")

    lines += ["", "## K vs V rank split", "",
              "Share of the rank budget each allocator gives to V (0.50 = even split).", "",
              "| Budget | uniform | energy | loss-aware |", "|---|---|---|---|"]
    for b in run.budgets:
        cells = []
        for m in METHODS:
            r = run.ranks(m, b)
            cells.append(fmt(r[:, 1].sum() / r.sum()))
        lines.append(f"| {round(b * 100)}% | " + " | ".join(cells) + " |")

    lines += ["", "## Energy vs loss-aware (per seed)", "",
              "| Budget | Seed | Layers that differ | Units that differ | PPL energy − loss | "
              "PIQA loss − energy (pp) | ARC loss − energy (pp) |",
              "|---|---|---|---|---|---|---|"]
    for r in run.energy_vs_loss:
        lines.append(f"| {round(float(r['budget_frac']) * 100)}% | {r['seed']} | "
                     f"{fmt(float(r['layer_disagreement']))} | {fmt(float(r['unit_disagreement']))} | "
                     f"{fmt(float(r['ppl_energy_minus_loss']), 3)} | {fmt(float(r['piqa_loss_minus_energy_pp']))} | "
                     f"{fmt(float(r['arc_loss_minus_energy_pp']))} |")

    v = run.verification
    lines += ["", "## Verification", "",
              f"- all_pass: **{v['all_pass']}**",
              f"- full-rank NLL, stock vs latent: {v['full_rank_nll']['stock']:.4f} vs "
              f"{v['full_rank_nll']['latent_chunked']:.4f} (|Δ| {v['full_rank_nll']['abs_diff']:.1e}, "
              f"tolerance {v['nll_tolerance']})",
              f"- prefill 64 + decode 32 vs stock: argmax agreement "
              f"{v['prefill64_decode32_vs_stock']['argmax_agreement']:.3f}, rel logit diff "
              f"{v['prefill64_decode32_vs_stock']['rel_logit_diff']:.4f}",
              f"- cache reset max |Δ|: {v['reset_max_abs_diff']}",
              f"- uniform 50% measured vs nominal bytes: {v['uniform50']['measured_cache_bytes']} vs "
              f"{v['uniform50']['nominal_cache_bytes']} (match {v['uniform50']['match']})",
              ""]
    return "\n".join(lines)


def fig_compare(runs):
    fig, axes = plt.subplots(1, len(METHODS), figsize=(13, 3.8), sharey=True)
    ls = ["-", "--", ":"]
    for ax, m in zip(axes, METHODS):
        for run, style in zip(runs, ls):
            base = run.metric("uncompressed", "ppl")
            ys = [run.stat(m, b, "ppl")[0] / base for b in run.budgets]
            ax.plot(run.budgets, ys, color=METHOD_COLOR[m], ls=style, marker=METHOD_MARKER[m],
                    ms=6, mec=SURFACE, mew=1.5, label=run.label)
        ax.axhline(1, color=MUTED, lw=1, ls="--")
        ax.set_title(METHOD_LABEL[m])
        ax.set_xlabel("KV cache retained")
        ax.set_xticks(runs[0].budgets, [f"{round(b * 100)}%" for b in runs[0].budgets])
        ax.legend(loc="upper right")
    axes[0].set_ylabel("PPL / uncompressed PPL")
    fig.suptitle("OPT checkpoints: WikiText-2 perplexity ratio vs cache budget", color=INK)
    return fig


def compare_md(runs):
    lines = ["# OPT checkpoint comparison", "", "PPL ratio = PPL / uncompressed PPL on WikiText-2.", "",
             "| Budget | Method | " + " | ".join(r.label for r in runs) + " |",
             "|---|---|" + "---|" * len(runs)]
    for b in runs[0].budgets:
        for m in METHODS:
            cells = [fmt(r.stat(m, b, "ppl")[0] / r.metric("uncompressed", "ppl"), 3) for r in runs]
            lines.append(f"| {round(b * 100)}% | {METHOD_LABEL[m]} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tags", nargs="*", help="default: every finished, non-smoke tag under results/opt/")
    args = p.parse_args()
    tags = args.tags or sorted(d.name for d in RESULTS.iterdir()
                               if d.is_dir() and is_finished(d) and not d.name.endswith("-smoke"))
    runs = []
    for tag in tags:
        if not is_finished(RESULTS / tag):
            print(f"skip {tag}: no summary.csv yet")
            continue
        run = Run(tag)
        for name, make in FIGURES.items():
            save(make(run), run.dir / "figures" / f"{name}.png")
        write(tables_md(run), run.dir / "tables.md")
        runs.append(run)
    if len(runs) >= 2:
        save(fig_compare(runs), RESULTS / "figures" / "compare.png")
        write(compare_md(runs), RESULTS / "compare.md")


if __name__ == "__main__":
    main()
