"""Figures and source tables for an RTX 3080 Ti continuation session.

    python -m research.campaign_report results/research/throughput/campaign/<session-id>

Reads only saved artifacts: the guard/telemetry CSVs and benchmark.json of the
session, plus completed full-protocol study summaries. Writes figures/ and
*_source.csv next to them. Partial or unaudited runs are never plotted as results.
"""
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.titlesize": 10,
    "axes.labelsize": 9, "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "legend.frameon": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .6,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8})


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def number(text):
    text = text.strip().split()[0] if text.strip() else ""
    return float(text) if text not in ("", "[N/A]", "N/A") else None


def thermal(root, figures):
    with open(root / "telemetry-bench-a.csv", encoding="utf-8") as stream:
        raw = [r for r in csv.reader(stream, skipinitialspace=True)][1:]
    t0 = datetime.strptime(raw[0][0], "%Y/%m/%d %H:%M:%S.%f")
    rows = [{"seconds": round((datetime.strptime(r[0], "%Y/%m/%d %H:%M:%S.%f") - t0).total_seconds(), 1),
             "temperature_c": number(r[1]), "sm_clock_mhz": number(r[2]), "power_w": number(r[3]),
             "utilization_pct": number(r[4]), "memory_used_mib": number(r[5]), "fan_pct": number(r[6])} for r in raw]
    write_csv(figures / "thermal_trip_source.csv", rows)
    s = [r["seconds"] for r in rows]
    fig, axes = plt.subplots(2, 2, figsize=(11, 5.6), sharex=True)
    panels = [("temperature_c", "GPU temperature (C)", ORANGE), ("power_w", "Board power (W)", BLUE),
              ("sm_clock_mhz", "SM clock (MHz)", AQUA), ("fan_pct", "Fan speed (%)", YELLOW)]
    for ax, (key, label, color) in zip(axes.flat, panels):
        ax.plot(s, [r[key] for r in rows], color=color, marker="o", ms=3)
        ax.set_title(label)
    axes[0, 0].axhline(85, color=MUTED, ls="--", lw=1)
    axes[0, 0].axhline(90, color=MUTED, ls=":", lw=1)
    axes[0, 0].annotate("guard: 2 samples >= 85 C", (s[0], 85), xytext=(2, 3), textcoords="offset points", fontsize=8, color=INK2)
    for ax in axes[1]:
        ax.set_xlabel("seconds since launch")
    fig.suptitle("Guarded Math-1.5B benchmark on the RTX 3080 Ti: 54 C to 89 C in ~60 s at ~395 W (guard stop)", color=INK)
    fig.tight_layout()
    fig.savefig(figures / "thermal_trip.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def benchmark(root, figures):
    data = json.loads((root / "bench-a-bs1-2" / "benchmark.json").read_text())
    case = data["cases"][0]
    capacity = 12497518592
    rows = [{"candidate": "legacy scorer", "median_seconds": case["legacy"]["median_seconds"],
             "samples": json.dumps(case["legacy"]["seconds"]), "peak_reserved_gib": case["legacy"]["peak_reserved_bytes"] / 2**30,
             "speedup_vs_legacy": 1.0, "max_doc_nll_error": 0.0}]
    for c in case["candidates"]:
        rows.append({"candidate": f"resident batch {c['batch_size']}", "median_seconds": c["median_seconds"],
                     "samples": json.dumps(c["seconds"]), "peak_reserved_gib": c["peak_reserved_bytes"] / 2**30,
                     "speedup_vs_legacy": c["speedup"], "max_doc_nll_error": c["agreement"]["max_document_mean_nll_error"]})
    write_csv(figures / "benchmark_full_case_source.csv", rows)
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 3.8))
    colors = [MUTED, BLUE, ORANGE]
    for i, (r, color) in enumerate(zip(rows, colors)):
        samples = json.loads(r["samples"])
        a.scatter([i] * len(samples), samples, color=color, s=18, zorder=3)
        a.hlines(r["median_seconds"], i - .25, i + .25, color=color, lw=2.5)
    a.axhline(rows[0]["median_seconds"] / 1.1, color=MUTED, ls="--", lw=1)
    a.annotate("10% speedup gate", (2.3, rows[0]["median_seconds"] / 1.1), xytext=(0, -11), textcoords="offset points",
               ha="right", fontsize=8, color=INK2)
    a.set_xticks(range(len(rows)), [r["candidate"] for r in rows])
    a.set_ylabel("seconds per 8 documents (5 timed repeats)")
    a.set_title("Full-rank case: no candidate is faster")
    b.bar(range(len(rows)), [r["peak_reserved_gib"] for r in rows], color=colors, width=.55)
    b.axhline(capacity / 2**30 - 1, color=MUTED, ls="--", lw=1)
    b.annotate("capacity - 1 GiB gate", (-0.3, capacity / 2**30 - 1), xytext=(0, 4), textcoords="offset points",
               ha="left", fontsize=8, color=INK2)
    b.set_xticks(range(len(rows)), [r["candidate"] for r in rows])
    b.set_ylabel("peak reserved VRAM (GiB)")
    b.set_title("Batch 2 leaves < 1 GiB free")
    fig.suptitle("Calibration scorer benchmark, Qwen2.5-Math-1.5B FP32 (1 of 4 planned cases completed before guard stop)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "benchmark_full_case.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def full_protocol(figures):
    studies = [("OPT-125M\nCPU FP32 (local)", "results/opt/opt125-full-cpu/summary.csv", "opt"),
               ("OPT-1.3B\nGPU FP16 (teammate, imported)", "results/opt/opt-1p3b/summary.csv", "opt"),
               ("OPT-2.7B\nGPU FP16 (teammate, imported)", "results/opt/opt-2p7b/summary.csv", "opt"),
               ("Qwen2.5-0.5B\nRTX 3080 Ti FP32 (audited)", "results/research/gpu/full_qwen05/results.json", "qwen"),
               ("Llama-3.2-1B\nColab L4 FP32 (audited)", "results/research/gpu/full_llama1/results.json", "qwen")]
    out = []
    for label, path, kind in studies:
        if kind == "opt":
            with open(path, encoding="utf-8") as stream:
                data = list(csv.DictReader(stream))
            native = float(next(r for r in data if r["condition"] == "uncompressed")["ppl"])
            for r in data:
                if r["method"] in ("uniform", "energy", "loss"):
                    out.append({"study": label.replace("\n", " "), "method": r["method"], "budget": float(r["budget_frac"]),
                                "seed": r["seed"], "ppl_ratio": float(r["ppl"]) / native})
        else:
            data = json.loads(Path(path).read_text())
            native = data["uncompressed"]["ppl"]
            for name, r in data.items():
                method = name.split("_")[0]
                if method in ("uniform", "energy", "loss"):
                    budget = int(name.split("_b")[1].split("_")[0]) / 100
                    seed = name.split("seed")[1] if "seed" in name else ""
                    out.append({"study": label.replace("\n", " "), "method": method, "budget": budget, "seed": seed,
                                "ppl_ratio": r["ppl"] / native})
    write_csv(figures / "full_protocol_quality_source.csv", out)
    fig, axes = plt.subplots(1, len(studies), figsize=(3.8 * len(studies), 4))
    color = {"uniform": BLUE, "energy": ORANGE, "loss": AQUA}
    for ax, (label, _, _) in zip(axes, studies):
        rows = [r for r in out if r["study"] == label.replace("\n", " ")]
        for m in ("uniform", "energy", "loss"):
            pts = [r for r in rows if r["method"] == m]
            budgets = sorted({r["budget"] for r in pts})
            mean = [sum(r["ppl_ratio"] for r in pts if r["budget"] == b) / sum(1 for r in pts if r["budget"] == b) for b in budgets]
            ax.plot(budgets, mean, color=color[m], marker="o", ms=4, label="loss-aware (mean; dots = 3 seeds)" if m == "loss" else m)
            if m == "loss":
                ax.scatter([r["budget"] for r in pts], [r["ppl_ratio"] for r in pts], color=color[m], s=10, alpha=.6)
        ax.axhline(1, color=MUTED, ls="--", lw=1)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        wide = max(r["ppl_ratio"] for r in rows) > 10
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter() if wide else
                                     matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.2g}" if 1 < v < 3 else ""))
        ax.set_xticks([.25, .5, .75], ["25%", "50%", "75%"])
        ax.set_xlabel("KV payload retained (equal bytes)")
        ax.set_title(label, fontsize=9)
    axes[0].set_ylabel("WT2 perplexity / native (log)")
    axes[0].legend(loc="upper right")
    fig.suptitle("All completed full-protocol studies (128 C4 docs x 3 seeds, full WT2/PIQA/ARC). Separate protocols: compare within a panel only", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "full_protocol_quality.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def llama1(figures):
    """Per-condition quality of the audited Colab L4 Llama-3.2-1B study."""
    data = json.loads(Path("results/research/gpu/full_llama1/results.json").read_text())
    native = data["uncompressed"]
    rows = []
    for name, r in data.items():
        method = name.split("_")[0]
        if method in ("uniform", "energy", "loss"):
            rows.append({"condition": name, "method": method, "budget": int(name.split("_b")[1].split("_")[0]) / 100,
                         "seed": name.split("seed")[1] if "seed" in name else "", "ppl": r["ppl"],
                         "piqa_acc": r["piqa"]["acc"], "arc_easy_acc": r["arc_easy"]["acc"], "cache_bytes": r["cache_bytes"]})
    write_csv(figures / "llama1_quality_source.csv", rows)
    color = {"uniform": BLUE, "energy": ORANGE, "loss": AQUA}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    panels = [("ppl", "WT2 perplexity (log; lower is better)", native["ppl"]),
              ("piqa_acc", "PIQA accuracy (higher is better)", native["piqa"]["acc"]),
              ("arc_easy_acc", "ARC-Easy accuracy (higher is better)", native["arc_easy"]["acc"])]
    for ax, (key, title, ref) in zip(axes, panels):
        for m, off in (("uniform", -.02), ("energy", 0), ("loss", .02)):
            pts = [r for r in rows if r["method"] == m]
            budgets = sorted({r["budget"] for r in pts})
            mean = [sum(r[key] for r in pts if r["budget"] == b) / sum(1 for r in pts if r["budget"] == b) for b in budgets]
            ax.plot([b + off for b in budgets], mean, color=color[m], marker="o", ms=4,
                    label="loss-aware (3 seeds)" if m == "loss" else m)
            if m == "loss":
                ax.scatter([r["budget"] + off for r in pts], [r[key] for r in pts], color=color[m], s=10, alpha=.6)
        ax.axhline(ref, color=MUTED, ls="--", lw=1)
        ax.annotate("native", (.23, ref), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2)
        if key == "ppl":
            ax.set_yscale("log")
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
        else:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.set_xticks([.25, .5, .75], ["25%", "50%", "75%"])
        ax.set_xlabel("KV payload retained (equal bytes)")
        ax.set_title(title)
    axes[0].legend(loc="upper right")
    fig.suptitle("Llama-3.2-1B full protocol on Colab L4 (FP32, TF32 off): loss-aware allocation beats energy and uniform at every budget",
                 color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(figures / "llama1_quality.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def run(root):
    root = Path(root)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    thermal(root, figures)
    benchmark(root, figures)
    full_protocol(figures)
    llama1(figures)
    print(figures, flush=True)


if __name__ == "__main__":
    run(sys.argv[1])
