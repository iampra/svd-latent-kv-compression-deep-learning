"""Resumable CPU pretrained pilot using shared data and exact equal-byte ranks."""

import argparse
import csv
import json
import math
from pathlib import Path
import time
from datetime import datetime, timezone

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapters.latent_lm import LatentLM
from allocation import RankOption, allocate, energy_options, uniform_ranks
from data import load
from data.build_manifests import MANIFEST_DIR
from evaluation import nll, tasks
from evaluation.lm import HFCachedLM
from protocol import unit_id
from research.common import environment, file_hash, paired_interval, write_json
from runner.environment import load_hf_token
from runner.llama import candidates_for, factorize_model, load_factors, verify
from compression.svd import factor_hash


def log(message):
    print(time.strftime("[%H:%M:%S] ") + message, flush=True)


def selected_data(tokenizer, config):
    length = config["sequence_length"]
    calibration = {}
    provenance = {}
    for seed in config["seeds"]:
        name = f"calibration_seed{seed}"
        docs = load.manifest(name)["documents"][:config["calibration_sequences"]]
        texts = load._c4_texts(docs, "train_file")
        calibration[seed] = load.doc_sequences(tokenizer, texts, length)
        provenance[name] = {"manifest_sha256": file_hash(MANIFEST_DIR / f"{name}.json"),
                            "selected_document_ids": [d["id"] for d in docs]}
    all_windows = load.wikitext2_windows(tokenizer, seq_len=length)
    count = config["evaluation_windows"]
    if count is None:
        count = len(all_windows)
    if count > len(all_windows):
        raise ValueError("Not enough WikiText-2 windows")
    indices = torch.linspace(0, len(all_windows) - 1, count).round().long().unique()
    if len(indices) != count:
        raise ValueError("Evaluation selection produced duplicate windows")
    provenance["evaluation"] = {"manifest_sha256": file_hash(MANIFEST_DIR / "wikitext2_test.json"),
        "window_indices": indices.tolist(), "available_windows": len(all_windows),
        "scope": "all complete nonoverlapping WikiText-2 test windows" if config["evaluation_windows"] is None else "fixed evenly spaced subset of nonoverlapping WikiText-2 test windows; not full benchmark"}
    return calibration, all_windows[indices], provenance


def record_nll(lm, windows, chunk):
    result = nll.perplexity(lm, windows, chunk)
    result["per_window_mean_nll"] = [r["nll_sum"] / r["n_tokens"] for r in result["per_sequence"]]
    # The evaluator resets after scoring; explicitly populate a fresh cache for
    # byte measurement at the same sequence length, then release it again.
    lm.reset()
    lm.step(windows[0:1])
    result["cache_bytes"] = lm.cache_bytes()
    if hasattr(lm, "cache") and hasattr(lm.cache, "metadata_byte_count"):
        result["position_metadata_bytes"] = lm.cache.metadata_byte_count()
    lm.reset()
    return result


def run(config_path):
    load_hf_token()
    config = json.loads(Path(config_path).read_text(encoding="utf-8"))
    device = torch.device(config.get("device", "cpu"))
    if device.type == "cuda":
        from research.cuda_runtime import require_cuda
        device=require_cuda()
    full_protocol = config.get("full_protocol", False)
    if full_protocol and (config["calibration_sequences"] != 128 or config["sequence_length"] != 1024
                          or config["seeds"] != [0,1,2] or config["evaluation_windows"] is not None):
        raise ValueError("Full protocol requires 128 documents, three seeds, 1024 tokens and all windows")
    torch.set_num_threads(config["threads"])
    torch.manual_seed(config["initialization_seed"])
    out = Path(config["output"])
    out.mkdir(parents=True, exist_ok=True)
    signature = {"protocol": f"shared-data-v1-{device.type}-full-v1" if full_protocol else f"shared-data-v1-{device.type}-exploratory-v1", "config": config}
    manifest_path = out / "run_spec.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != signature:
        raise ValueError("Existing run has a different specification; choose a new output")
    write_json(manifest_path, signature)
    log(f"Loading {config['model_id']}@{config['revision']} as FP32 on {device}")
    tok = AutoTokenizer.from_pretrained(config["model_id"], revision=config["revision"])
    model = AutoModelForCausalLM.from_pretrained(config["model_id"], revision=config["revision"],
        dtype=torch.float32, attn_implementation="eager").to(device).eval()
    if device.type=="cuda":
        docs=[d for seed in config["seeds"] for d in load.manifest(f"calibration_seed{seed}")["documents"][:config["calibration_sequences"]]]
        load._c4_texts(docs,"train_file")
    calibration, evaluation, provenance = selected_data(tok, config)
    write_json(out / "manifest.json", {"config": config, "environment": environment(),
        "parameter_count": sum(p.numel() for p in model.parameters()), "data": provenance,
        "scope": f"full checkpoint protocol on {device.type}; independent reproduction remains separate" if full_protocol else "predeclared bounded pilot; independent full protocol replication remains separate"})
    factor_dir = Path(config["factor_directory"])
    if (factor_dir / "manifest.json").exists():
        factors, paths = load_factors(factor_dir, len(model.model.layers))
        digest, hashes = factor_hash(paths)
        old = json.loads((factor_dir / "manifest.json").read_text())
        if old != {"model_id": config["model_id"], "revision": config["revision"], "factor_hash": digest, "file_hashes": hashes}:
            raise ValueError("Factor provenance/hash mismatch")
        log("Reused hash-verified factors")
    else:
        log("Computing prefix SVD bases")
        factors, paths = factorize_model(model, factor_dir)
        digest, hashes = factor_hash(paths)
        write_json(factor_dir / "manifest.json", {"model_id": config["model_id"], "revision": config["revision"],
                                                 "factor_hash": digest, "file_hashes": hashes})
    write_json(out / "factor_provenance.json", {"factor_hash": digest, "file_hashes": hashes})
    candidates = candidates_for(factors, config["rank_fractions"])
    spectra = {unit_id(i, u): triple[1].tolist() for i, kv in factors.items() for u, triple in kv.items()}
    write_json(out / "spectra.json", spectra)
    parity_path = out / "verification.json"
    if not parity_path.exists():
        log("Verifying pretrained full-rank and cached decoding")
        if config.get("numerical_gate_version", 1) == 2:
            from research.verification import verify_latent_path
            verification = verify_latent_path(model, factors, evaluation[:1, :32].to(device))
            write_json(parity_path, verification)
            if not verification["passed"]:
                raise AssertionError("Amended numerical gate failed; no compression outcomes accepted")
        else:
            write_json(parity_path, verify(model, factors, evaluation[:1, :32].to(device), atol=1e-4, rtol=1e-4))
    elif not json.loads(parity_path.read_text())["passed"]:
        raise ValueError("Previous parity verification failed")
    metrics_dir = out / "metrics"
    def evaluate(name, lm, allocation=None):
        path = metrics_dir / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
        log("Evaluating " + name)
        start = time.perf_counter()
        result = record_nll(lm, evaluation, config["chunk_size"])
        result.update(condition=name, seconds=time.perf_counter()-start)
        if full_protocol:
            result["nll_seconds"] = result["seconds"]
            result["piqa"] = tasks.piqa(lm,tok,load.piqa_examples(),config["chunk_size"])
            result["arc_easy"] = tasks.arc_easy(lm,tok,load.arc_easy_examples(),config["chunk_size"])
            result["seconds"] = time.perf_counter()-start
        if allocation is not None:
            result["allocation"] = allocation
            expected = config["sequence_length"] * sum(allocation["ranks_by_unit"].values()) * 4
            if result["cache_bytes"] != expected:
                raise AssertionError("Actual latent bytes do not equal the predeclared budget")
        write_json(path, result)
        return result
    reference = evaluate("uncompressed", HFCachedLM(model))
    baseline_results={"uncompressed":reference}
    if config.get("half_storage_baseline",False):
        from evaluation.half_cache import HalfStorageLM
        half=evaluate("half_storage",HalfStorageLM(model))
        if half["cache_bytes"]*2!=reference["cache_bytes"]:
            raise AssertionError("FP16 storage baseline did not halve native FP32 KV bytes")
        baseline_results["half_storage"]=half
    lm = LatentLM(model, factors)
    full = {u: max(grid) for u, grid in candidates.items()}
    results = baseline_results
    try:
        forecast_path=out/("gpu_forecast.json" if device.type=="cuda" else "cpu_forecast.json")
        if full_protocol and not forecast_path.exists():
            lm.set_ranks(full)
            start = time.perf_counter()
            nll.mean_nll(lm,calibration[config["seeds"][0]][:4],config["chunk_size"])
            seconds = time.perf_counter()-start
            trials = sum(len(grid)-1 for grid in candidates.values())
            forecast = seconds/4*128*(trials+1)*len(config["seeds"])
            remaining=(datetime.fromisoformat(config["calibration_finish_before_utc"])-datetime.now(timezone.utc)).total_seconds() if "calibration_finish_before_utc" in config else config["max_calibration_hours"]*3600
            write_json(forecast_path,{"four_document_seconds":seconds,
                "trials_per_seed":trials,"estimated_calibration_seconds":forecast,
                "remaining_seconds_before_calibration_cutoff":remaining,
                "fits_with_50_percent_runtime_margin":forecast*1.5<remaining,
                "caveat":"linear extrapolation; evaluation runtime is additional"})
        if full_protocol and not json.loads(forecast_path.read_text())["fits_with_50_percent_runtime_margin"]:
            raise RuntimeError("Measured calibration forecast exceeds deadline allowance; retain evidence and revise queue")
        results["full_rank"] = evaluate("full_rank", lm, {"ranks_by_unit": full})
        energy = energy_options(spectra, candidates, 4)
        for frac in config["budgets"]:
            uniform = uniform_ranks(candidates, frac)
            target = sum(uniform.values()) * 4
            for method, ranks in (("uniform", uniform), ("energy", allocate(energy, target, exact=True).ranks)):
                name = f"{method}_b{round(frac*100)}"
                lm.set_ranks(ranks)
                results[name] = evaluate(name, lm, {"ranks_by_unit": ranks, "bytes_per_token": target})
        for seed, sequences in calibration.items():
            path = out / f"sensitivity_seed{seed}.json"
            rows = json.loads(path.read_text()) if path.exists() else {}
            if "baseline_nll" not in rows:
                lm.set_ranks(full)
                rows["baseline_nll"] = nll.mean_nll(lm, sequences, config["chunk_size"])["mean_nll"]
                rows["units"] = {}
                write_json(path, rows)
            for u in sorted(candidates):
                saved = rows["units"].setdefault(u, {})
                for rank in candidates[u]:
                    if str(rank) in saved:
                        continue
                    start = time.perf_counter()
                    if rank == full[u]:
                        loss = rows["baseline_nll"]
                    else:
                        trial = dict(full)
                        trial[u] = rank
                        lm.set_ranks(trial)
                        loss = nll.mean_nll(lm, sequences, config["chunk_size"])["mean_nll"]
                    saved[str(rank)] = {"mean_nll": loss, "delta_nll": loss - rows["baseline_nll"],
                                        "seconds": time.perf_counter()-start}
                    write_json(path, rows)
                    log(f"seed {seed} {u} r{rank}: delta NLL {loss-rows['baseline_nll']:+.5f}")
            options = {u: [RankOption(rank, rank*4, rows["units"][u][str(rank)]["delta_nll"])
                           for rank in grid] for u, grid in candidates.items()}
            for frac in config["budgets"]:
                target = sum(uniform_ranks(candidates, frac).values()) * 4
                solution = allocate(options, target, exact=True)
                lm.set_ranks(solution.ranks)
                name = f"loss_b{round(frac*100)}_seed{seed}"
                results[name] = evaluate(name, lm, {"ranks_by_unit": solution.ranks, "bytes_per_token": target,
                                                  "predicted_additive_delta_nll": solution.objective})
        comparisons = {}
        for seed in config["seeds"]:
            for frac in config["budgets"]:
                energy_name = f"energy_b{round(frac*100)}"
                loss_name = f"loss_b{round(frac*100)}_seed{seed}"
                comparisons[loss_name] = paired_interval(results[energy_name]["per_window_mean_nll"],
                                                         results[loss_name]["per_window_mean_nll"])
        write_json(out / "comparisons.json", comparisons)
    finally:
        lm.close()
    write_json(out / "results.json", results)
    write_json(out / "completion.json", {"status": f"completed_full_small_model_{device.type}_protocol" if full_protocol else f"completed_{device.type}_pilot", "metrics": len(results),
        "full_protocol_complete": full_protocol, "device":str(device), "limitations": ["one checkpoint",f"{device.type} FP32", "independent reproduction pending"] if full_protocol else ["small calibration subset", "short contexts", "sampled held-out windows", "no reasoning task accuracy implied by NLL"]})
    log("Completed " + str(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    run(parser.parse_args().config)
