"""Regenerate audited tables and figures from saved outcomes; never select ranks."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from research.common import file_hash, write_json

ROOT = Path("results/research")
STUDIES = ("math-parent-cpu", "deepseek-distill-cpu-gate2", "audio-whisper-tiny", "video-smolvlm2",
           "reasoning-parent", "reasoning-distill")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def csv_file(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def rank(values):
    """Average ranks for ties, no scipy dependency or inferential p-value."""
    values = np.asarray(values)
    order = np.argsort(values, kind="stable")
    out = np.empty(len(values), dtype=float)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        out[order[start:end]] = (start + end - 1)/2
        start = end
    return out


def spearman(x, y):
    x, y = rank(x), rank(y)
    return None if np.std(x) == 0 or np.std(y) == 0 else float(np.corrcoef(x, y)[0, 1])


def audit_historical():
    rows = []
    for path in sorted(Path("results/opt/opt-1p3b/metrics").glob("*.json")):
        result = read(path)
        rows.append({"study": "imported-opt-1p3b", "condition": result["condition"],
            "mean_nll": result["mean_nll"], "ppl": result["ppl"],
            "piqa_acc": result["piqa"]["acc"], "arc_easy_acc": result["arc_easy"]["acc"],
            "kv_bytes": result["memory"]["measured_cache_bytes"],
            "bytes_match": result["memory"]["match"], "independently_rerun": False})
    dtype_rows = []
    for row in csv.DictReader(Path("results/qwen25/qwen25_final_comparison.csv").open()):
        tag = row["checkpoint"].lower().replace(".", "p")
        manifest = read(f"results/qwen25/qwen25-{tag}_manifest.json")
        # Historical metrics cache contains 512 tokens. This native figure is
        # geometry-derived BF16 payload, not an observed peak-memory reading.
        native = 512*manifest["n_layers"]*2*manifest["kv_out_dim"]*2
        dtype_rows.append({"checkpoint": row["checkpoint"], "retained_rank_pct": int(row["retained_pct"]),
            "runtime_dtype": manifest["dtype_runtime"], "latent_dtype": "float32",
            "latent_payload_bytes": int(row["cache_bytes"]), "theoretical_native_bf16_payload_bytes": native,
            "latent_over_native_bf16": int(row["cache_bytes"])/native,
            "native_payload_is_derived_not_measured": True})
    return rows, dtype_rows


def mechanism_rows(directory):
    rows = []
    spectra_path = directory/"spectra.json"
    if not spectra_path.exists():
        return rows
    spectra = read(spectra_path)
    for path in sorted(directory.glob("sensitivity_*.json")):
        saved = read(path)
        groups = {}
        for unit, options in saved["units"].items():
            s = np.asarray(spectra[unit], dtype=float)
            squared = s*s
            for text_rank, value in options.items():
                r = int(text_rank)
                if r == len(s):
                    continue
                delta = value["delta_nll"] if isinstance(value, dict) else value
                groups.setdefault(r/len(s), []).append((unit, float(squared[r:].sum()/squared.sum()), delta))
        for fraction, observations in groups.items():
            for kind in ("all", "k", "v"):
                selected = [r for r in observations if kind == "all" or r[0].endswith("_"+kind)]
                if len(selected) < 3:
                    continue
                rows.append({"study": directory.name, "calibration": path.stem,
                    "rank_fraction": fraction, "unit_type": kind, "n_units": len(selected),
                    "energy_loss_spearman": spearman([r[1] for r in selected], [r[2] for r in selected]),
                    "negative_single_unit_deltas": sum(r[2] < 0 for r in selected),
                    "scope": "descriptive within-rank correlation; layers are dependent; no p-value"})
    return rows


def analyze(figures=True):
    out = ROOT/"analysis"
    out.mkdir(parents=True, exist_ok=True)
    metrics, contrasts, memory, ledger, mechanisms, inventory = [], [], [], [], [], []
    for study in STUDIES:
        directory = ROOT/study
        done = directory/"completion.json"
        results_path = directory/"results.json"
        ledger.append({"study": study, "completion_file_exists": done.exists(),
                       "status": read(done)["status"] if done.exists() else "pending_or_running"})
        if not done.exists() or not results_path.exists():
            continue  # Do not mix partial runs into completed-outcome figures.
        results = read(results_path)
        baseline = results["uncompressed"]
        for name, result in results.items():
            if "mean_nll" in result:
                metrics.append({"study": study, "condition": name, "mean_nll": result["mean_nll"],
                    "delta_native_nll": result["mean_nll"]-baseline["mean_nll"],
                    "ppl_ratio_to_native": math.exp(result["mean_nll"]-baseline["mean_nll"]),
                    "wer": result.get("wer", ""), "teacher_kl": result.get("mean_teacher_kl", ""),
                    "truncated_generations": result.get("truncated_generations", "")})
            else:
                metrics.append({"study": study, "condition": name, "answer_nll": result["mean_answer_nll"],
                    "delta_native_answer_nll": result["mean_answer_nll"]-baseline["mean_answer_nll"],
                    "exact_match_under_cap": result.get("exact_match_under_cap", ""),
                    "truncated_generations": result.get("truncated_generations", "")})
            if name.startswith("loss_b"):
                budget = name.split("_")[1]
                energy = results["energy_"+budget]
                key = "mean_nll" if "mean_nll" in result else "mean_answer_nll"
                contrasts.append({"study": study, "condition": name,
                    "loss_minus_energy_nll": result[key]-energy[key],
                    "loss_over_energy_ppl": math.exp(result[key]-energy[key]),
                    "directional_improvement": result[key] < energy[key],
                    "metric": key, "primary_text_budget": budget == "b50" and study in STUDIES[:2]})
            if "per_example" in result:
                for row in result["per_example"]:
                    memory.append({"study": study, "condition": name, "id": row["id"],
                        "self_kv_bytes": row["self_attention_bytes"], "cross_kv_bytes": row["cross_attention_bytes"],
                        "encoder_feature_bytes": row["encoder_feature_bytes"],
                        "self_plus_cross_bytes": row["self_attention_bytes"]+row["cross_attention_bytes"]})
        mechanisms.extend(mechanism_rows(directory))
        # Hash evidence files, excluding logs, source data and tensors. This
        # records machine integrity, never human verification of a claim.
        for path in sorted(directory.rglob("*.json")):
            inventory.append({"path": path.as_posix(), "sha256": file_hash(path), "human_verified": False})
    historical, dtype = audit_historical()
    csv_file(out/"metrics.csv", metrics)
    csv_file(out/"loss_vs_energy.csv", contrasts)
    csv_file(out/"speech_memory.csv", memory)
    csv_file(out/"energy_loss_correlations.csv", mechanisms)
    csv_file(out/"imported_opt_metrics.csv", historical)
    csv_file(out/"historical_qwen_dtype_audit.csv", dtype)
    write_json(out/"study_status.json", ledger)
    write_json(out/"evidence_inventory.json", {"human_verification_complete": False, "files": inventory})
    lines = ["# Generated outcome tables", "", "Regenerate with `python -m research.analyze`. Completed runs only.",
             "No cross-tokenizer raw PPL comparison; no inferential significance claim.", "",
             "| Study | Condition | NLL | Change vs native | Other outcome |", "|---|---|---:|---:|---|"]
    for row in metrics:
        value = row.get("mean_nll", row.get("answer_nll"))
        delta = row.get("delta_native_nll", row.get("delta_native_answer_nll"))
        other = f"WER {row['wer']:.4f}" if row.get("wer", "") != "" else f"KL {row['teacher_kl']:.4f}" if row.get("teacher_kl", "") != "" else f"EM {row['exact_match_under_cap']:.2f}" if row.get("exact_match_under_cap", "") != "" else ""
        lines.append(f"| {row['study']} | {row['condition']} | {value:.5f} | {delta:+.5f} | {other} |")
    (out/"TABLES.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    if figures:
        plot(out, metrics, historical)
    print(json.dumps({"completed_studies": sum(r["completion_file_exists"] for r in ledger),
                      "outcome_rows": len(metrics), "evidence_files": len(inventory)}))


def plot(out, metrics, historical):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "none"})
    groups = [("imported-opt-1p3b", historical)] + [(s, [r for r in metrics if r["study"] == s]) for s in STUDIES[:3]]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    for ax, (study, rows) in zip(axes.flat, groups):
        ax.set_title(study.replace("-", " "))
        if not rows:
            ax.text(.5, .5, "Run incomplete", ha="center", transform=ax.transAxes)
            continue
        indexed = {r["condition"]: r for r in rows}
        native = indexed["uncompressed"]["mean_nll"]
        for method, color, marker in (("uniform", "#777777", "s"), ("energy", "#0072B2", "o"), ("loss", "#D55E00", "^")):
            x, y, low, high = [], [], [], []
            for budget in (25, 50, 75):
                names = [f"loss_b{budget}_seed{s}" for s in range(3)] if method == "loss" else [f"{method}_b{budget}"]
                values = [indexed[n]["mean_nll"]-native for n in names if n in indexed]
                if not values:
                    continue
                x.append(budget); y.append(np.mean(values)); low.append(np.mean(values)-min(values)); high.append(max(values)-np.mean(values))
            ax.errorbar(x, y, yerr=[low, high], label=method, color=color, marker=marker, capsize=3)
        ax.axhline(0, color="black", lw=.7)
        ax.set_xlabel("Retained targeted KV payload (%)")
        ax.set_ylabel("NLL change vs native")
        ax.set_xticks([25, 50, 75])
        ax.legend(fontsize=8)
    fig.suptitle("Allocation quality at equal payload within each study\nLoss: mean and range of three calibration seeds; not confidence intervals", fontsize=12)
    fig.savefig(out/"allocation_quality.png", dpi=180)
    fig.savefig(out/"allocation_quality.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figures", action="store_true")
    analyze(figures=not parser.parse_args().no_figures)
