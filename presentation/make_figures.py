"""Four-model presentation figures from the committed result files.

    python presentation/make_figures.py

OPT-1.3B / 2.7B come from this checkout; OPT-125M and Qwen2.5-0.5B are read from
origin/main with `git show`, so no branch switch is needed.
"""
import csv
import io
import json
import subprocess
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NATIVE = "#52514e"
METHODS = {  # categorical slots 1-3, same as the per-model OPT figures
    "uniform": ("Uniform", "#2a78d6", "o"),
    "energy": ("Energy", "#eb6834", "s"),
    "loss": ("Loss-aware", "#1baf7a", "D"),
}
BUDGETS = [0.25, 0.5, 0.75]
SEEDS = [0, 1, 2]
MODELS = ["OPT-125M", "OPT-1.3B", "OPT-2.7B", "Qwen2.5-0.5B"]

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 15, "axes.titleweight": "bold",
    "axes.labelsize": 13, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE, "legend.frameon": False,
})


def git_show(path):
    return subprocess.run(["git", "show", f"origin/main:{path}"], cwd=ROOT, capture_output=True,
                          text=True, check=True).stdout


def from_summary(text):
    return {r["condition"]: {"ppl": float(r["ppl"]), "piqa": float(r["piqa_acc"]), "arc": float(r["arc_acc"])}
            for r in csv.DictReader(io.StringIO(text))}


def from_qwen_metrics():
    out = {}
    names = ["uncompressed"] + [f"{m}_b{round(b * 100)}" for b in BUDGETS for m in ("uniform", "energy")]
    names += [f"loss_b{round(b * 100)}_seed{s}" for b in BUDGETS for s in SEEDS]
    for n in names:
        d = json.loads(git_show(f"results/research/gpu/full_qwen05/metrics/{n}.json"))
        out[n] = {"ppl": d["ppl"], "piqa": d["piqa"]["acc"], "arc": d["arc_easy"]["acc"]}
    return out


def load():
    return {
        "OPT-125M": from_summary(git_show("results/opt/opt125-full-cpu/summary.csv")),
        "OPT-1.3B": from_summary((ROOT / "results/opt/opt-1p3b/summary.csv").read_text()),
        "OPT-2.7B": from_summary((ROOT / "results/opt/opt-2p7b/summary.csv").read_text()),
        "Qwen2.5-0.5B": from_qwen_metrics(),
    }


def value(d, method, budget, key):
    """Returns (value, low, high); low/high are the seed range for loss-aware."""
    tag = f"b{round(budget * 100)}"
    if method == "loss":
        vals = [d[f"loss_{tag}_seed{s}"][key] for s in SEEDS]
        return sum(vals) / len(vals), min(vals), max(vals)
    v = d[f"{method}_{tag}"][key]
    return v, v, v


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", OUT / name)


def method_legend(fig, extra=(), bars=False, y=0.93):
    if bars:
        handles = [Patch(color=c, label=l) for l, c, _ in METHODS.values()]
    else:
        handles = [Line2D([], [], color=c, marker=m, lw=2, ms=8, label=l) for l, c, m in METHODS.values()]
    handles += list(extra)
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), bbox_to_anchor=(0.5, y), fontsize=13)


# ---- 1. PPL ratio vs budget, one panel per model -------------------------------------
def fig_ppl_curves(data):
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8))
    for ax, model in zip(axes, MODELS):
        d = data[model]
        native = d["uncompressed"]["ppl"]
        xs = [b * 100 for b in BUDGETS]
        for key, (label, color, marker) in METHODS.items():
            v = [value(d, key, b, "ppl") for b in BUDGETS]
            ys = [x[0] / native for x in v]
            lo = [(x[0] - x[1]) / native for x in v]
            hi = [(x[2] - x[0]) / native for x in v]
            ax.errorbar(xs, ys, yerr=[lo, hi] if key == "loss" else None, color=color, marker=marker,
                        lw=2, ms=8, capsize=4, mec=SURFACE, mew=1.5, zorder=3)
        ax.axhline(1, color=NATIVE, lw=1.2, ls="--", zorder=1)
        ax.set_yscale("log")
        ax.set_title(model)
        ax.set_xticks(xs, [f"{int(x)}%" for x in xs])
        ax.set_xlabel("KV cache kept")
        ticks = [1, 10, 100, 1000] if model == "Qwen2.5-0.5B" else [1, 1.1, 1.25, 1.5, 2]
        ax.set_yticks(ticks, [f"{t:g}×" for t in ticks])
        ax.yaxis.set_minor_locator(plt.NullLocator())
    axes[0].set_ylabel("Perplexity ÷ native (log)")
    fig.suptitle("WikiText-2 perplexity relative to the native model, at equal KV bytes",
                 fontsize=16, fontweight="bold", color=INK, y=1.08)
    method_legend(fig, [Line2D([], [], color=NATIVE, ls="--", lw=1.2, label="Native (1×)")], y=0.95)
    fig.text(0.5, -0.04, "Lower is better. Loss-aware: mean of 3 calibration seeds, bars = min–max. "
             "Each panel has its own scale.", ha="center", color=INK2, fontsize=11)
    save(fig, "ppl_ratio_vs_budget_4models.png")


# ---- 2. Bars at one budget, small multiples with own scales ----------------------------
def fig_budget_bars(data, budget, fname):
    fig, axes = plt.subplots(1, 4, figsize=(17, 5), gridspec_kw={"wspace": 0.32})
    for ax, model in zip(axes, MODELS):
        d = data[model]
        native = d["uncompressed"]["ppl"]
        bars = [("Native", native, native, native, NATIVE)]
        for key, (label, color, _) in METHODS.items():
            v, lo, hi = value(d, key, budget, "ppl")
            bars.append((label, lo if key == "loss" else v, lo, hi, color))
        xs = range(len(bars))
        heights = [b[1] for b in bars]
        ax.bar(xs, heights, width=0.72, color=[b[4] for b in bars], edgecolor=SURFACE, linewidth=2, zorder=3)
        loss = bars[-1]
        ax.errorbar(3, loss[2], yerr=[[0], [loss[3] - loss[2]]], color=INK, capsize=6, lw=1.5, zorder=4)
        log = max(heights) / min(heights) > 20
        if log:
            ax.set_yscale("log")
            ax.set_ylim(min(heights) * 0.7, max(b[3] for b in bars) * 3)
            ticks = [t for t in (10, 100, 1000, 10000) if min(heights) * 0.7 <= t <= max(b[3] for b in bars) * 3]
            ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
            ax.yaxis.set_minor_formatter(plt.NullFormatter())
        else:
            ax.set_ylim(0, max(b[3] for b in bars) * 1.18)
        for x, b in zip(xs, bars):
            def num(v):
                return f"{v:,.0f}" if v >= 1000 else f"{v:.0f}" if v >= 100 else f"{v:.2f}"
            text = f"{num(b[2])}–{num(b[3])}" if b[0] == "Loss-aware" else num(b[1])
            top = b[3]
            ax.text(x, top * (1.12 if log else 1.0) + (0 if log else max(heights) * 0.02), text,
                    ha="center", va="bottom", fontsize=10, color=INK)
        ax.set_xticks(list(xs), [b[0].replace("Loss-aware", "Loss") for b in bars], fontsize=11.5)
        ax.set_title(model + ("\n(log scale)" if log else "\n "))
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("WikiText-2 perplexity")
    fig.suptitle(f"Perplexity at {round(budget * 100)}% KV bytes", fontsize=16, fontweight="bold", color=INK, y=1.1)
    fig.text(0.5, -0.04, "Lower is better. Loss bar = best of 3 seeds; whisker reaches the worst seed. "
             "Each panel has its own scale.", ha="center", color=INK2, fontsize=11)
    save(fig, fname)


# ---- 3. Accuracy change vs native at 50% ------------------------------------------------
def fig_accuracy(data, budget=0.5):
    groups = [MODELS[:3], MODELS[3:]]
    fig, axes = plt.subplots(1, 4, figsize=(17, 5.2), gridspec_kw={"width_ratios": [3, 1.2, 3, 1.2]})
    width = 0.26
    panels = [(axes[0], "piqa", "PIQA", groups[0]), (axes[1], "piqa", "PIQA", groups[1]),
              (axes[2], "arc", "ARC-Easy", groups[0]), (axes[3], "arc", "ARC-Easy", groups[1])]
    for ax, key, title, models in panels:
        for i, (m, (label, color, _)) in enumerate(METHODS.items()):
            for j, model in enumerate(models):
                d = data[model]
                native = d["uncompressed"][key]
                v, lo, hi = value(d, m, budget, key)
                x = j + (i - 1) * width
                ax.bar(x, 100 * (v - native), width=width, color=color, edgecolor=SURFACE, linewidth=2, zorder=3)
                if m == "loss":
                    ax.errorbar(x, 100 * (v - native), yerr=[[100 * (v - lo)], [100 * (hi - v)]],
                                color=INK, capsize=4, lw=1.3, zorder=4)
        ax.axhline(0, color=NATIVE, lw=1.2, zorder=2)
        ax.set_xticks(range(len(models)), models, fontsize=11.5)
        ax.set_title(title if len(models) > 1 else f"{title}\n(own scale)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylim(-4, 1)
    axes[2].set_ylim(-4, 1)
    axes[0].set_ylabel("Accuracy change vs native (points)")
    fig.suptitle(f"Downstream accuracy at {round(budget * 100)}% KV bytes", fontsize=16, fontweight="bold",
                 color=INK, y=1.03)
    method_legend(fig, bars=True, y=0.9)
    fig.text(0.5, -0.04, "0 = native accuracy; above 0 = better than native. Loss-aware: mean of 3 seeds, "
             "whisker = min–max. Qwen panels use their own scale.", ha="center", color=INK2, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.9])
    save(fig, f"accuracy_change_{round(budget * 100)}pct_4models.png")


def write_table(data):
    rows = []
    for model in MODELS:
        d = data[model]
        rows.append(f"| {model} | native | {d['uncompressed']['ppl']:.3f} | {100 * d['uncompressed']['piqa']:.2f} "
                    f"| {100 * d['uncompressed']['arc']:.2f} |")
        for b in BUDGETS:
            for m, (label, _, _) in METHODS.items():
                p, a, c = (value(d, m, b, k) for k in ("ppl", "piqa", "arc"))
                fmt = (lambda t, s=1: f"{s * t[1]:.2f}–{s * t[2]:.2f}") if m == "loss" else (
                    lambda t, s=1: f"{s * t[0]:.2f}")
                rows.append(f"| {model} | {label} {round(b * 100)}% | {fmt(p)} | {fmt(a, 100)} | {fmt(c, 100)} |")
    (OUT.parent / "numbers.md").write_text(
        "# Numbers behind the figures\n\nGenerated by `make_figures.py`. Loss-aware shows the min–max over "
        "3 calibration seeds.\n\n| Model | Condition | WikiText-2 PPL | PIQA % | ARC-Easy % |\n|---|---|---|---|---|\n"
        + "\n".join(rows) + "\n")


if __name__ == "__main__":
    data = load()
    fig_ppl_curves(data)
    for b in BUDGETS:
        fig_budget_bars(data, b, f"ppl_bars_{round(b * 100)}pct_4models.png")
    fig_accuracy(data)
    write_table(data)
