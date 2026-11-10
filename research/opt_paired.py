"""Recover OPT per-example dumps and compute paired window/example contrasts.

The imported OPT-1.3B/2.7B runs wrote per-window WT2 NLL and per-example PIQA/ARC
rows to results/opt/<tag>/per_example/, which Git ignores. When the original run
directory is still available, `--recover` verifies every dump against the tracked
summary.csv/metrics (exact PPL and accuracy) before storing a gzip copy and a hash
manifest. `--analyze` then compares conditions on aligned windows/examples.
Intervals are conditional descriptive bootstraps (research.common.paired_interval),
not population or seed-level confidence intervals.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path

import numpy as np

from research.common import file_hash, paired_interval, write_json

TAGS = ("opt-1p3b", "opt-2p7b")
ROOT = Path("results/opt")
RECOVERED = "per_example_recovered"
OUT = Path("results/research/analysis")


def read_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def summarize(rows):
    nll = sum(r["nll_sum"] for r in rows if r["task"] == "wikitext2")
    tokens = sum(r["n_tokens"] for r in rows if r["task"] == "wikitext2")
    acc = {t: float(np.mean([r["correct"] for r in rows if r["task"] == t])) for t in ("piqa", "arc_easy")}
    return {"ppl": math.exp(nll / tokens), "n_tokens": tokens, **acc}


def recover(source_root):
    for tag in TAGS:
        source = Path(source_root) / tag / "per_example"
        summary = {r["condition"]: r for r in csv.DictReader((ROOT / tag / "summary.csv").open())}
        target = ROOT / tag / RECOVERED
        target.mkdir(parents=True, exist_ok=True)
        entries = {}
        for path in sorted(source.glob("*.jsonl")):
            name = path.stem
            rows = read_rows(path)
            got = summarize(rows)
            metrics = json.loads((ROOT / tag / "metrics" / f"{name}.json").read_text())
            checks = {"ppl_vs_summary": math.isclose(got["ppl"], float(summary[name]["ppl"]), rel_tol=1e-12),
                      "tokens_vs_metrics": got["n_tokens"] == metrics["n_tokens"],
                      "piqa_vs_metrics": math.isclose(got["piqa"], metrics["piqa"]["acc"], rel_tol=1e-12),
                      "arc_vs_metrics": math.isclose(got["arc_easy"], metrics["arc_easy"]["acc"], rel_tol=1e-12)}
            if not all(checks.values()):
                raise ValueError(f"{tag}/{name} does not reproduce its tracked metrics: {checks}")
            gz = target / f"{name}.jsonl.gz"
            with open(gz, "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as stream:
                stream.write(path.read_bytes())
            entries[name] = {"source_sha256": file_hash(path), "gzip_sha256": file_hash(gz), "rows": len(rows), "checks": checks}
        if set(entries) != set(summary):
            raise ValueError(f"{tag}: recovered {sorted(entries)} but summary has {sorted(summary)}")
        write_json(target / "manifest.json", {
            "tag": tag, "source_directory": source.as_posix(), "conditions": entries,
            "provenance": "Original ignored per_example dumps from the teammate's GPU run on the same host; "
                          "each reproduces tracked summary PPL and metrics accuracy exactly. Recovered, not rerun."})
        print(f"{tag}: recovered {len(entries)} conditions", flush=True)


def units(rows):
    windows = {r["window"]: r["nll_sum"] / r["n_tokens"] for r in rows if r["task"] == "wikitext2"}
    examples = {t: {r["id"]: float(r["correct"]) for r in rows if r["task"] == t} for t in ("piqa", "arc_easy")}
    return {"wikitext2": windows, **examples}


def contrast(reference, trial):
    out = {}
    for task in ("wikitext2", "piqa", "arc_easy"):
        keys = sorted(reference[task])
        if keys != sorted(trial[task]):
            raise ValueError("Misaligned evaluation units for " + task)
        ref = [reference[task][k] for k in keys]
        new = [trial[task][k] for k in keys]
        interval = paired_interval(ref, new)
        row = {"mean_delta": interval["mean_delta_nll"], "low": interval["descriptive_bootstrap_95"][0],
               "high": interval["descriptive_bootstrap_95"][1], "n_units": len(keys)}
        if task != "wikitext2":
            row["trial_only_correct"] = sum(1 for a, b in zip(ref, new) if b > a)
            row["reference_only_correct"] = sum(1 for a, b in zip(ref, new) if a > b)
        out[task] = row
    return out


def analyze():
    records = []
    for tag in TAGS:
        root = ROOT / tag / RECOVERED
        data = {p.name[:-len(".jsonl.gz")]: units(read_rows(p)) for p in sorted(root.glob("*.jsonl.gz"))}
        budgets = sorted({int(n.split("_b")[1].split("_")[0]) for n in data if "_b" in n}, reverse=True)
        for b in budgets:
            pairs = [("uniform", f"uniform_b{b}", "energy", f"energy_b{b}")]
            for s in (0, 1, 2):
                pairs += [("energy", f"energy_b{b}", f"loss_seed{s}", f"loss_b{b}_seed{s}"),
                          ("uncompressed", "uncompressed", f"loss_seed{s}", f"loss_b{b}_seed{s}")]
            pairs.append(("uncompressed", "uncompressed", "energy", f"energy_b{b}"))
            for ref_label, ref, new_label, new in pairs:
                for task, row in contrast(data[ref], data[new]).items():
                    records.append({"model": tag, "budget_pct": b, "reference": ref_label, "trial": new_label,
                                    "task": task, **row})
    OUT.mkdir(parents=True, exist_ok=True)
    fields = ["model", "budget_pct", "reference", "trial", "task", "n_units", "mean_delta", "low", "high",
              "trial_only_correct", "reference_only_correct"]
    with open(OUT / "opt_paired_contrasts.csv", "w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    write_json(OUT / "opt_paired_contrasts.json", {
        "units": "wikitext2: per-window mean NLL (trial - reference, nats; lower is better); piqa/arc_easy: per-example correctness (trial - reference; higher is better)",
        "interval": "research.common.paired_interval, seed 20261025, 5000 resamples; conditional descriptive, not population significance",
        "source": [str(ROOT / t / RECOVERED / "manifest.json") for t in TAGS], "rows": records})
    print(f"wrote {OUT / 'opt_paired_contrasts.csv'} ({len(records)} rows)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--recover", metavar="SOURCE_RESULTS_OPT", help="original results/opt directory holding per_example/")
    parser.add_argument("--analyze", action="store_true")
    args = parser.parse_args()
    if args.recover:
        recover(args.recover)
    if args.analyze:
        analyze()
