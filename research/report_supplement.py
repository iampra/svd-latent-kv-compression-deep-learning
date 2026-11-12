"""OPT evidence supplement for the whole-project report: tables, figures, source CSVs.

Reads only tracked artifacts (summary.csv, allocations/, metrics/, the recovered
paired contrasts). Three OPT studies are kept separate: they differ in device,
precision, checkpoint and provenance and are never pooled.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

OUT = Path("results/research/project-report")
STUDIES = [
    ("opt125-full-cpu", "OPT-125M", "local CPU, FP32, research agent"),
    ("opt-1p3b", "OPT-1.3B", "imported GPU, FP16, teammate"),
    ("opt-2p7b", "OPT-2.7B", "imported GPU, FP16, teammate (completed Oct 25-27)"),
]
METHODS = ("uniform", "energy", "loss")
COLOR = {"uniform": "#2a78d6", "energy": "#eb6834", "loss": "#1baf7a"}
MARK = {"uniform": "o", "energy": "s", "loss": "D"}
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8})


def rows(tag):
    with open(Path("results/opt") / tag / "summary.csv", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def allocation(tag, condition):
    return json.loads((Path("results/opt") / tag / "allocations" / f"{condition}.json").read_text())


def study_table(tag, label, origin):
    data = rows(tag)
    native = next(r for r in data if r["condition"] == "uncompressed")
    order = {"uncompressed": 0, "full_rank": 1, "uniform": 2, "energy": 3, "loss": 4}
    data.sort(key=lambda r: (-float(r["budget_frac"]), order[r["method"]], r["seed"]))
    lines = [f"### {label} ({origin})", "",
             "| Condition | Cache bytes @1024 | PPL | PPL / native | PIQA | ARC-Easy | Construction s |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for r in data:
        cs = r["construction_seconds"]
        lines.append(f"| {r['condition']} | {int(r['cache_bytes']):,} | {float(r['ppl']):.4f} | "
                     f"{float(r['ppl']) / float(native['ppl']):.4f} | {float(r['piqa_acc']) * 100:.2f}% | "
                     f"{float(r['arc_acc']) * 100:.2f}% | {float(cs):.1f} |" if cs else
                     f"| {r['condition']} | {int(r['cache_bytes']):,} | {float(r['ppl']):.4f} | "
                     f"{float(r['ppl']) / float(native['ppl']):.4f} | {float(r['piqa_acc']) * 100:.2f}% | "
                     f"{float(r['arc_acc']) * 100:.2f}% | - |")
    return lines + [""]


def surrogate_rows():
    """Solver objective (summed single-unit calibration dNLL) vs realised held-out dNLL."""
    out = []
    for tag, label, _ in STUDIES:
        data = {r["condition"]: r for r in rows(tag)}
        native = math.log(float(data["uncompressed"]["ppl"]))
        floor = json.loads((Path("results/opt") / tag / "factors.json").read_text())["rank_grid"]["k"][0]
        for name, r in data.items():
            if r["method"] != "loss":
                continue
            a = allocation(tag, name)
            out.append({"model": label, "condition": name, "budget_pct": round(float(r["budget_frac"]) * 100),
                        "seed": r["seed"], "predicted_calibration_dnll": a["objective"],
                        "realised_wt2_dnll": math.log(float(r["ppl"])) - native,
                        "units_at_min_rank": sum(1 for u in a["ranks"] for v in u.values() if v == floor),
                        "rank_slack": a.get("rank_slack")})
    return out


def write_csv(path, records):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def fig_curves(path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    source = []
    for ax, (tag, label, origin) in zip(axes, STUDIES):
        data = rows(tag)
        native = float(next(r for r in data if r["condition"] == "uncompressed")["ppl"])
        for m in METHODS:
            pts = sorted((float(r["budget_frac"]), float(r["ppl"]) / native, r["seed"]) for r in data if r["method"] == m)
            budgets = sorted({b for b, _, _ in pts})
            means = [sum(v for b2, v, _ in pts if b2 == b) / sum(1 for b2, _, _ in pts if b2 == b) for b in budgets]
            ax.plot(budgets, means, color=COLOR[m], marker=MARK[m], ms=5, mec=SURFACE, mew=1.2,
                    label="loss-aware (mean; dots = seeds)" if m == "loss" else m)
            if m == "loss":
                ax.scatter([b for b, _, _ in pts], [v for _, v, _ in pts], color=COLOR[m], s=12, alpha=.6, zorder=3)
            source += [{"model": label, "method": m, "budget_frac": b, "seed": s, "ppl_ratio": v} for b, v, s in pts]
        ax.axhline(1, color=MUTED, ls="--", lw=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.2g"))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%.2g"))
        ax.set_xticks([.25, .5, .75], ["25%", "50%", "75%"])
        ax.set_xlabel("KV payload retained (equal bytes across methods)")
        ax.set_title(f"{label}\n{origin}", fontsize=9)
    axes[0].set_ylabel("WT2 perplexity / native (log)")
    axes[0].legend(loc="upper right")
    fig.suptitle("OPT studies, every budget and seed (separate protocols; do not pool)", color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return source


def fig_paired(path):
    with open("results/research/analysis/opt_paired_contrasts.csv", encoding="utf-8") as stream:
        data = [r for r in csv.DictReader(stream) if r["reference"] == "energy" and r["trial"].startswith("loss")]
    tasks = [("wikitext2", "WT2 per-window NLL\n(loss - energy, nats; < 0 favours loss)", -1),
             ("piqa", "PIQA correctness\n(loss - energy; > 0 favours loss)", 1),
             ("arc_easy", "ARC-Easy correctness\n(loss - energy; > 0 favours loss)", 1)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=True)
    labels = []
    for model in ("opt-1p3b", "opt-2p7b"):
        for b in ("75", "50", "25"):
            for s in ("0", "1", "2"):
                labels.append((model, b, "loss_seed" + s))
    for ax, (task, title, _) in zip(axes, tasks):
        for i, (model, b, trial) in enumerate(labels):
            r = next(x for x in data if x["model"] == model and x["budget_pct"] == b and x["trial"] == trial and x["task"] == task)
            m, lo, hi = float(r["mean_delta"]), float(r["low"]), float(r["high"])
            color = "#2a78d6" if model == "opt-1p3b" else "#eb6834"
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=color, ms=4, capsize=2, lw=1.2)
        ax.axvline(0, color=MUTED, lw=1)
        ax.set_title(title, fontsize=9)
        ax.invert_yaxis()
    axes[0].set_yticks(range(len(labels)), [f"{'1.3B' if m == 'opt-1p3b' else '2.7B'} {b}% s{t[-1]}" for m, b, t in labels], fontsize=7)
    axes[0].errorbar([], [], fmt="o", color="#2a78d6", label="OPT-1.3B")
    axes[0].errorbar([], [], fmt="o", color="#eb6834", label="OPT-2.7B")
    axes[0].legend(loc="lower left")
    fig.suptitle("Paired loss-aware vs energy contrasts on recovered per-window/per-example data "
                 "(bars: conditional descriptive bootstrap 95%, not population CIs)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def fig_surrogate(path, records):
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    marks = {"OPT-125M": "o", "OPT-1.3B": "s", "OPT-2.7B": "D"}
    colors = {75: "#1baf7a", 50: "#2a78d6", 25: "#eb6834"}
    for r in records:
        ax.scatter(r["predicted_calibration_dnll"], r["realised_wt2_dnll"], marker=marks[r["model"]],
                   color=colors[r["budget_pct"]], s=40, edgecolor=SURFACE, lw=1)
    lim = max(max(r["realised_wt2_dnll"] for r in records), .05) * 1.1
    ax.plot([0, lim], [0, lim], color=MUTED, ls=":", lw=1)
    for m, k in marks.items():
        ax.scatter([], [], marker=k, color=INK2, label=m)
    for b, c in colors.items():
        ax.scatter([], [], marker="o", color=c, label=f"{b}% budget")
    ax.legend(loc="upper left", ncol=2)
    ax.set_xlabel("solver objective: summed single-unit calibration dNLL (nats)")
    ax.set_ylabel("realised WT2 dNLL vs native (nats)")
    ax.set_title("Additive surrogate vs realised joint damage (dotted: y = x)\ndifferent data: calibration vs WT2, so indicative only", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def run():
    figures = OUT / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    lines = ["# OPT evidence supplement", "",
             "Generated by `python -m research.report_supplement` from tracked artifacts. The three studies differ in "
             "device, precision, checkpoint and provenance; compare methods within a study only.", ""]
    for study in STUDIES:
        lines += study_table(*study)
    surrogate = surrogate_rows()
    write_csv(OUT / "opt_surrogate_vs_realised.csv", surrogate)
    write_csv(OUT / "opt_allocation_curves.csv", fig_curves(figures / "opt_allocation_curves.png"))
    fig_paired(figures / "opt_paired_contrasts.png")
    fig_surrogate(figures / "opt_surrogate.png", surrogate)
    lines += ["### Additive surrogate vs realised damage (loss-aware conditions)", "",
              "| Model | Condition | Predicted calibration dNLL | Realised WT2 dNLL | Units at minimum rank |",
              "|---|---|---:|---:|---:|"]
    lines += [f"| {r['model']} | {r['condition']} | {r['predicted_calibration_dnll']:.4f} | {r['realised_wt2_dnll']:.4f} | "
              f"{r['units_at_min_rank']} |" for r in surrogate]
    lines += ["", "![OPT allocation curves](figures/opt_allocation_curves.png)", "",
              "![Paired loss vs energy](figures/opt_paired_contrasts.png)", "",
              "![Surrogate vs realised](figures/opt_surrogate.png)", ""]
    (OUT / "OPT_SUPPLEMENT.md").write_text("\n".join(lines), encoding="utf-8", newline="\n")
    print(OUT / "OPT_SUPPLEMENT.md", flush=True)


if __name__ == "__main__":
    run()
