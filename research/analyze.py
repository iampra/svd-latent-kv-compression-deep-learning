"""Regenerate audited tables and figures from saved outcomes; never select ranks."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from research.common import file_hash, write_json

ROOT = Path("results/research")
STUDIES = ("math-parent-cpu", "deepseek-distill-cpu-gate2", "audio-whisper-tiny", "video-smolvlm2",
           "reasoning-parent", "reasoning-distill", "math-parent-budget75-ablation")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def evidence_hash(path, mode="raw_bytes"):
    data = Path(path).read_bytes()
    if mode == "canonical_lf":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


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
    from research.rescore_reasoning import rescore
    rescore(ROOT)
    metrics, contrasts, memory, ledger, mechanisms, inventory, allocations = [], [], [], [], [], [], []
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
            rank_map = result.get("allocation", {}).get("ranks_by_unit") or result.get("ranks")
            if rank_map:
                for unit, r in rank_map.items():
                    allocations.append({"study": study, "condition": name, "unit": unit,
                                        "kind": unit.rsplit("_", 1)[1], "rank": r})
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
                comparisons_file = directory/"comparisons.json"
                if comparisons_file.exists():
                    comparison = read(comparisons_file)[name]
                    contrasts[-1].update(descriptive_bootstrap_low=comparison["descriptive_bootstrap_95"][0],
                        descriptive_bootstrap_high=comparison["descriptive_bootstrap_95"][1],
                        interval_scope="conditional paired windows; not population inference")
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
            inventory.append({"path": path.as_posix(), "sha256": file_hash(path), "hash_mode": "raw_bytes", "human_verified": False})
    historical, dtype = audit_historical()
    supporting = [ROOT/"test_validation.json", ROOT/"environment-packages.json", ROOT/"llama_access_check.json", ROOT/"architecture_audit.json", ROOT/"input_manifest_audit.json", ROOT/"tokenization_audit.json",
                  ROOT/"deepseek-distill-cpu/failure.json"]
    supporting += sorted((ROOT/"input-manifests").glob("*.json"))
    supporting += [ROOT/"logs/deepseek-distill.log", ROOT/"logs/final-tests.log", ROOT/"logs/final-tests-67.log", ROOT/"logs/final-tests-68.log", ROOT/"logs/video-probe.log", ROOT/"logs/video-probe-pyav.log", Path("research/harness_reference.json")]
    for study, logfile in (("math-parent-cpu", "math-parent.log"), ("deepseek-distill-cpu-gate2", "deepseek-distill-gate2.log"),
                           ("audio-whisper-tiny", "audio.log"), ("video-smolvlm2", "video.log"),
                           ("reasoning-parent", "reasoning-parent.log"), ("reasoning-distill", "reasoning-distill.log"),
                           ("math-parent-budget75-ablation", "math-budget75-ablation.log")):
        if (ROOT/study/"completion.json").exists():
            supporting.append(ROOT/"logs"/logfile)
    supporting += sorted(Path("results/opt/opt-1p3b").glob("*.json"))
    supporting += sorted(Path("results/opt/opt-1p3b/metrics").glob("*.json"))
    supporting += sorted(Path("results/qwen25").glob("*manifest.json"))
    supporting += [Path("results/qwen25/qwen25_final_comparison.csv")]
    for path in supporting:
        if path.exists():
            mode = "raw_bytes" if path.is_relative_to(ROOT) else "canonical_lf"
            inventory.append({"path": path.as_posix(), "sha256": evidence_hash(path, mode), "hash_mode": mode, "human_verified": False})
    csv_file(out/"metrics.csv", metrics)
    csv_file(out/"allocations.csv", allocations)
    csv_file(out/"loss_vs_energy.csv", contrasts)
    csv_file(out/"speech_memory.csv", memory)
    csv_file(out/"energy_loss_correlations.csv", mechanisms)
    csv_file(out/"imported_opt_metrics.csv", historical)
    opt_manifest = read("results/opt/opt-1p3b/manifest.json")
    prepared = 2*opt_manifest["config"]["num_hidden_layers"]*2*opt_manifest["config"]["hidden_size"]**2*2
    native_peak = read("results/opt/opt-1p3b/metrics/uncompressed.json")["memory"]["peak_allocated_bytes"]
    peak_rows = []
    for path in sorted(Path("results/opt/opt-1p3b/metrics").glob("*.json")):
        result = read(path)
        mem = result["memory"]
        peak_rows.append({"condition": result["condition"], "cache_payload_bytes_measured": mem["measured_cache_bytes"],
            "legacy_nominal_selected_factor_bytes": mem["factor_bytes"],
            "full_prepared_basis_bytes_derived": 0 if result["condition"] == "uncompressed" else prepared,
            "imported_peak_allocated_bytes": mem["peak_allocated_bytes"],
            "peak_minus_native_bytes": mem["peak_allocated_bytes"]-native_peak,
            "peak_over_native": mem["peak_allocated_bytes"]/native_peak,
            "scope": "imported one-window chunked NLL CUDA allocation probe; not independent reproduction or full-task process peak"})
    csv_file(out/"imported_opt_memory_audit.csv", peak_rows)
    indexed_opt = {row["condition"]: row for row in historical}
    imported_contrasts = []
    for budget in (75, 50, 25):
        energy = indexed_opt[f"energy_b{budget}"]
        losses = [indexed_opt[f"loss_b{budget}_seed{s}"] for s in range(3)]
        imported_contrasts.append({"budget_pct": budget, "energy_ppl": energy["ppl"],
            "loss_ppl_seed_range": [min(r["ppl"] for r in losses), max(r["ppl"] for r in losses)],
            "loss_minus_energy_nll": [r["mean_nll"]-energy["mean_nll"] for r in losses],
            "piqa_acc_difference": [r["piqa_acc"]-energy["piqa_acc"] for r in losses],
            "arc_easy_acc_difference": [r["arc_easy_acc"]-energy["arc_easy_acc"] for r in losses],
            "scope": "imported aggregate results; no paired inferential interval without per-example evidence"})
    write_json(out/"imported_opt_contrasts.json", imported_contrasts)
    csv_file(out/"historical_qwen_dtype_audit.csv", dtype)
    if (ROOT/"architecture_audit.json").exists():
        architecture = read(ROOT/"architecture_audit.json")
        storage = []
        for study in STUDIES[:2]:
            if not (ROOT/study/"completion.json").exists():
                continue
            cfg = read(ROOT/study/"run_spec.json")["config"]
            geom = architecture[cfg["model_id"]]["config"]
            d_in = geom["hidden_size"]
            d_out = geom["num_key_value_heads"]*(d_in//geom["num_attention_heads"])
            r = min(d_in, d_out)
            factor_payload = 2*geom["num_hidden_layers"]*(d_out*r+r+r*d_in)*4
            outcomes = read(ROOT/study/"results.json")
            saved = outcomes["uncompressed"]["cache_bytes"]-outcomes["energy_b50"]["cache_bytes"]
            storage.append({"study": study, "full_U_S_Vh_tensor_payload_bytes_derived": factor_payload,
                "cache_payload_saved_at_50pct_measured": saved,
                "factor_payload_over_cache_saving": factor_payload/saved,
                "lower_bound_break_even_tokens_derived": factor_payload/(saved/cfg["sequence_length"]),
                "scope": "factor tensors alone; prepared bases/metadata/workspaces also cost memory; not measured process peak"})
        csv_file(out/"text_factor_overhead.csv", storage)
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
                x.append(budget); y.append(np.mean(values)); low.append(max(0., np.mean(values)-min(values))); high.append(max(0., max(values)-np.mean(values)))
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
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    video_path = ROOT/"video-smolvlm2/results.json"
    names = ["uncompressed", "uniform", "energy", "loss_text_only", "loss_video"]
    labels = ["Native", "Uniform", "Energy", "Loss: text", "Loss: video"]
    colors = ["#222222", "#777777", "#0072B2", "#CC79A7", "#D55E00"]
    if video_path.exists():
        video = read(video_path)
        for ax, field, title in ((axes[0, 0], "mean_teacher_kl", "Video: teacher distribution KL"),
                                 (axes[0, 1], "mean_nll", "Video: teacher-caption NLL")):
            for i, name in enumerate(names):
                rows = video[name]["per_clip"]
                metric = "teacher_kl" if field == "mean_teacher_kl" else "nll"
                ax.scatter([i-.08, i, i+.08], [r[metric] for r in rows], color=colors[i], alpha=.5, s=24)
                ax.scatter(i, video[name][field], color=colors[i], marker="_", s=350, linewidths=2)
            ax.set_xticks(range(5), labels, rotation=20)
            ax.set_title(title)
            ax.set_ylabel("Nats; lower preserves teacher better")
    audio_path = ROOT/"audio-whisper-tiny/results.json"
    if audio_path.exists():
        audio = read(audio_path)
        ax = axes[1, 0]
        for name, label, color in (("uncompressed", "Native", "#222222"), ("energy_b50", "Uniform = energy", "#0072B2"),
                                   ("loss_b50_seed0", "Loss seed 0", "#D55E00"), ("loss_b50_seed1", "Loss seed 1", "#CC79A7"),
                                   ("loss_b50_seed2", "Loss seed 2", "#009E73")):
            r = audio[name]
            ax.scatter(r["mean_nll"], r["wer"]*100, label=label, color=color, s=40)
        ax.set_title("Speech at 50% self-KV: likelihood vs recognition")
        ax.set_xlabel("Transcript NLL (nats)"); ax.set_ylabel("Word error rate (%)")
        ax.legend(fontsize=8, loc="lower right")
        ax = axes[1, 1]
        rows = [audio[n]["per_example"][0] for n in ("uncompressed", "loss_b50_seed0")]
        bottom = np.zeros(2)
        for field, label, color in (("cross_attention_bytes", "Cross KV", "#0072B2"),
                                    ("encoder_feature_bytes", "Encoder features", "#999999"),
                                    ("self_attention_bytes", "Self KV", "#D55E00")):
            values = np.array([r[field] for r in rows])/2**20
            ax.bar([0, 1], values, bottom=bottom, color=color, label=label, width=.5)
            bottom += values
        ax.set_xticks([0, 1], ["Native", "50% self-KV"])
        ax.set_title("One speech example: untargeted memory dominates")
        ax.set_ylim(0, float(max(bottom))*1.15)
        ax.set_ylabel("Payload + encoded features (MiB)")
        ax.legend(fontsize=8, loc="lower left")
        ax.text(.5, .97, "Weights, SVD bases, workspaces excluded", transform=ax.transAxes, ha="center", va="top", fontsize=8)
    fig.suptitle("Bounded multimodal diagnostics\nVideo: 3 fixture clips (dots), mean (bar); speech: 8 recordings, no population inference", fontsize=12)
    fig.savefig(out/"multimodal_outcomes.png", dpi=180)
    fig.savefig(out/"multimodal_outcomes.svg")
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), constrained_layout=True)
    for ax, (study, rows) in zip(axes, groups[:3]):
        ax.set_title(study.replace("-", " "), fontsize=10)
        if not rows:
            ax.text(.5, .5, "Run incomplete", ha="center", transform=ax.transAxes)
            continue
        indexed = {r["condition"]: r for r in rows}
        energy = indexed["energy_b50"]["mean_nll"]
        comparisons_path = ROOT/study/"comparisons.json"
        comparisons = read(comparisons_path) if comparisons_path.exists() else {}
        for seed in range(3):
            name = f"loss_b50_seed{seed}"
            delta = indexed[name]["mean_nll"]-energy
            if comparisons:
                lo, hi = comparisons[name]["descriptive_bootstrap_95"]
                ax.plot([seed, seed], [lo, hi], color="#D55E00", lw=2)
            ax.scatter(seed, delta, color="#D55E00", s=35)
        ax.axhline(0, color="black", lw=.8, ls="--")
        ax.set_xticks([0, 1, 2], ["Seed 0", "Seed 1", "Seed 2"])
        ax.set_ylabel("Loss minus energy NLL (nats)")
        ax.text(.5, .90, "Descriptive paired-window intervals" if comparisons else "Imported; intervals unavailable",
                transform=ax.transAxes, va="top", ha="center", fontsize=8)
    fig.suptitle("50% retained KV: prespecified text contrast\nLower favors loss allocation; panels have different scales and protocols", fontsize=12)
    fig.savefig(out/"text_primary_contrast.png", dpi=180)
    fig.savefig(out/"text_primary_contrast.svg")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-figures", action="store_true")
    analyze(figures=not parser.parse_args().no_figures)
