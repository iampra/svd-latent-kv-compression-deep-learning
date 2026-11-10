"""CUDA benchmark only: never changes suite settings or resumes experimental outputs."""
import argparse
import gc
import json
from pathlib import Path
import statistics
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapters.latent_lm import LatentLM
from compression.svd import factor_hash
from data import load
from evaluation import batched_nll, nll
from research.common import environment, file_hash, write_json
from research.cuda_runtime import require_cuda
from research.verification import verify_latent_path
from runner.environment import load_hf_token
from runner.llama import candidates_for, load_factors


def compare(reference, candidate, tolerance=1e-5):
    if reference["n_tokens"] != candidate["n_tokens"] or len(reference["per_sequence"]) != len(candidate["per_sequence"]):
        return {"passed": False, "reason": "document/token count mismatch"}
    errors = [abs(a["nll_sum"] / a["n_tokens"] - b["nll_sum"] / b["n_tokens"])
              for a, b in zip(reference["per_sequence"], candidate["per_sequence"])]
    finite = all(torch.isfinite(torch.tensor(x)).item() for x in errors)
    return {"passed": finite and max(errors) <= tolerance,
            "max_document_mean_nll_error": max(errors) if finite else None,
            "absolute_tolerance": tolerance}


def measure(fn, repeats):
    fn()  # untimed warm-up; timing includes scoring and summary transfer
    times = []
    allocated = reserved = 0
    for _ in range(repeats):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
        allocated = max(allocated, torch.cuda.max_memory_allocated())
        reserved = max(reserved, torch.cuda.max_memory_reserved())
    return result, {"seconds": times, "median_seconds": statistics.median(times),
                    "peak_allocated_bytes": allocated, "peak_reserved_bytes": reserved}


def run(args):
    device = require_cuda()
    if args.documents < 2 or args.repeats < 2 or any(b < 1 for b in args.batch_sizes):
        raise ValueError("Use >=2 documents/repeats and positive batch sizes")
    out = Path(args.output)
    if out.exists():
        raise ValueError("Choose a new benchmark output directory; existing evidence is preserved")
    cfg = json.loads(Path(args.config).read_text())
    load_hf_token()
    torch.set_num_threads(cfg.get("threads", 6))
    torch.manual_seed(cfg.get("initialization_seed", 0))
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    docs = load.manifest("calibration_seed0")["documents"][:args.documents]
    if len(docs) != args.documents:
        raise ValueError("Requested documents exceed the frozen manifest")
    sequences = load.doc_sequences(tok, load._c4_texts(docs, "train_file"), cfg["sequence_length"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"],
                dtype=torch.float32, attn_implementation="eager").to(device).eval()
    # Require the original factors: no expensive, potentially different refactorization.
    factors, paths = load_factors(args.factors or cfg["factor_directory"], len(model.model.layers))
    digest, hashes = factor_hash(paths)
    report = {"config": cfg, "config_sha256": file_hash(args.config), "factor_hash": digest,
              "factor_files": hashes, "environment": environment(), "documents": docs,
              "source_hashes": {p: file_hash(p) for p in ["evaluation/batched_nll.py", "evaluation/nll.py", "research/benchmark_calibration.py", "adapters/llama/adapter.py"]},
              "documents_count": args.documents, "repeats": args.repeats,
              "scope": "execution microbenchmark, not completed calibration or quality evidence",
              "tolerance": "max absolute per-document mean NLL error <= 1e-5; provisional execution gate",
              "cases": [], "recommendation": None}
    write_json(out / "benchmark.json", report)
    gate = verify_latent_path(model, factors, sequences[:1, :32].to(device))
    write_json(out / "verification.json", gate)
    if not gate["passed"]:
        raise ValueError("Original numerical gate failed")
    grid = candidates_for(factors, cfg["rank_fractions"])
    full = {u: max(ranks) for u, ranks in grid.items()}
    first, last = list(grid)[0], list(grid)[-1]
    conditions = {"full": full,
                  "uniform_half": {u: min(grid[u], key=lambda r: abs(r - full[u] / 2)) for u in full},
                  "first_unit_min": {**full, first: min(grid[first])},
                  "last_unit_min": {**full, last: min(grid[last])}}
    resident = sequences.to(device)
    report["resident_input_bytes"] = resident.numel() * resident.element_size()
    report["timing_scope"] = "legacy includes normal input transfers; optimized inputs staged once outside timing; model/factor load excluded"
    lm = LatentLM(model, factors)
    try:
        for name, ranks in conditions.items():
            lm.set_ranks(ranks)
            reference, timing = measure(lambda: nll.mean_nll(lm, sequences, cfg["chunk_size"]), args.repeats)
            case = {"condition": name, "ranks": ranks, "legacy": timing,
                    "legacy_document_mean_nll": [p["nll_sum"] / p["n_tokens"] for p in reference["per_sequence"]],
                    "candidates": []}
            report["cases"].append(case)
            write_json(out / "benchmark.json", report)
            for batch_size in dict.fromkeys(args.batch_sizes):
                try:
                    result, timing = measure(lambda: batched_nll.mean_nll(lm, resident, cfg["chunk_size"], batch_size), args.repeats)
                    check = compare(reference, result)
                    entry = {"batch_size": batch_size, **timing, "agreement": check,
                             "speedup": case["legacy"]["median_seconds"] / timing["median_seconds"],
                             "tokens_per_second": result["n_tokens"] / timing["median_seconds"],
                             "document_mean_nll": [p["nll_sum"] / p["n_tokens"] for p in result["per_sequence"]]}
                except torch.cuda.OutOfMemoryError:
                    lm.reset()
                    gc.collect()
                    torch.cuda.empty_cache()
                    entry = {"batch_size": batch_size, "oom": True}
                case["candidates"].append(entry)
                write_json(out / "benchmark.json", report)
                print(name, batch_size, entry, flush=True)
        total = torch.cuda.get_device_properties(device).total_memory
        eligible = []
        for batch_size in sorted(set(args.batch_sizes)):
            rows = [next(e for e in c["candidates"] if e["batch_size"] == batch_size) for c in report["cases"]]
            if all(not r.get("oom") and r["agreement"]["passed"] and r["speedup"] >= 1.1
                   and total - r["peak_reserved_bytes"] >= 1024**3 for r in rows):
                eligible.append((min(r["speedup"] for r in rows), batch_size))
        report["recommendation"] = {"batch_size": max(eligible)[1] if eligible else None,
             "rule": "all four cases pass; >=10% median speedup in each; >=1 GiB unreserved device capacity; validate full calibration and sustained load before adoption",
             "production_enabled": False}
        report["completed"] = True
        write_json(out / "benchmark.json", report)
    finally:
        lm.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/research/gpu/full_math15.json")
    parser.add_argument("--factors", help="Original factor directory; defaults to config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--documents", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 2])
    run(parser.parse_args())
