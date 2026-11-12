"""Run `python -m runner.llama smoke` or `python -m runner.llama run --help`."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import random

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

from adapters.llama import LlamaLatentCache, install, uninstall
from allocation import allocate, energy_options, uniform_ranks
from allocation.sensitivity import measure_sensitivity
from compression.svd import factor_hash, factorize
from protocol import latent_bytes, ranks_from_units, unit_id
from schemas import ExperimentConfig


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def factorize_model(model, directory=None):
    factors = {}
    paths = []
    for i, layer in enumerate(model.model.layers):
        factors[i] = {}
        for kind in ("k", "v"):
            print(f"SVD: layer {i + 1}/{len(model.model.layers)} {kind}", flush=True)
            triple = factorize(getattr(layer.self_attn, kind + "_proj").weight)
            factors[i][kind] = triple
            if directory is not None:
                path = Path(directory) / f"{unit_id(i, kind)}.pt"
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save(dict(zip(("U", "S", "Vh"), triple)), path)
                paths.append(path)
    return factors, paths


def load_factors(directory, n_layers):
    """Accept Member 1's tensor tuple or U/S/Vh dictionary, using weights_only."""
    factors, paths = {}, []
    for i in range(n_layers):
        factors[i] = {}
        for kind in ("k", "v"):
            path = Path(directory) / f"{unit_id(i, kind)}.pt"
            data = torch.load(path, map_location="cpu", weights_only=True)
            factors[i][kind] = tuple(data[k] for k in ("U", "S", "Vh")) if isinstance(data, dict) else tuple(data)
            paths.append(path)
    return factors, paths


def candidates_for(factors, fractions):
    return {unit_id(i, kind): sorted({max(1, int(round(len(triple[1]) * f))) for f in fractions})
            for i, kv in factors.items() for kind, triple in kv.items()}


@torch.inference_mode()
def mean_nll(model, blocks, factors=None, ranks=None, latent_dtype=torch.float32):
    """Token-weighted next-token NLL on independent, unpadded token blocks.

    This integration metric accepts Member 3's pretokenized evaluation inputs;
    it does not implement benchmark dataset selection or task harnesses.
    """
    device = next(model.parameters()).device
    patched = factors is not None
    if patched:
        install(model, factors, ranks_from_units(ranks))
    total_loss, total_tokens, max_bytes = 0.0, 0, 0
    try:
        for block in blocks:
            ids = torch.tensor([block], dtype=torch.long, device=device)
            cache = LlamaLatentCache(len(model.model.layers), latent_dtype) if patched else None
            output = model(ids, past_key_values=cache, use_cache=True)
            logits = output.logits[:, :-1].float()
            targets = ids[:, 1:]
            total_loss += F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum").item()
            total_tokens += targets.numel()
            if patched:
                actual = output.past_key_values.byte_count()
                expected = latent_bytes(ranks_from_units(ranks), len(block), element_size=torch.empty((), dtype=latent_dtype).element_size())
                if actual != expected:
                    raise AssertionError(f"Cache payload mismatch: {actual} != {expected}")
                max_bytes = max(max_bytes, actual)
            else:
                actual = sum(t.numel() * t.element_size() for layer in output.past_key_values.layers
                             for t in (layer.keys, layer.values))
                max_bytes = max(max_bytes, actual)
    finally:
        if patched:
            uninstall(model)
    if total_tokens == 0:
        raise ValueError("No next-token targets in input blocks")
    return total_loss / total_tokens, max_bytes


@torch.inference_mode()
def verify(model, factors, ids, latent_dtype=torch.float32, atol=2e-5, rtol=2e-5):
    """Enforce full-rank logits parity, chunked decoding parity and reset parity."""
    original = model(ids, use_cache=False).logits.float()
    full = {i: {kind: len(t[1]) for kind, t in kv.items()} for i, kv in factors.items()}
    install(model, factors, full)
    try:
        cache = LlamaLatentCache(len(full), latent_dtype)
        whole = model(ids, past_key_values=cache, use_cache=True).logits.float()
        payload_bytes = cache.byte_count()
        assert payload_bytes == latent_bytes(full, ids.shape[1], ids.shape[0], torch.empty((), dtype=latent_dtype).element_size())
        cache.reset()
        cut = max(1, ids.shape[1] // 2)
        pieces = [model(ids[:, :cut], past_key_values=cache, use_cache=True).logits.float()]
        for start in range(cut, ids.shape[1], 2):
            pieces.append(model(ids[:, start:start + 2], past_key_values=cache, use_cache=True).logits.float())
        split = torch.cat(pieces, dim=1)
        cache.reset()
        reset = model(ids, past_key_values=cache, use_cache=True).logits.float()
        torch.testing.assert_close(whole, original, atol=atol, rtol=rtol)
        torch.testing.assert_close(split, whole, atol=atol, rtol=rtol)
        torch.testing.assert_close(reset, whole, atol=atol, rtol=rtol)
        return {"full_rank_max_abs": (whole - original).abs().max().item(),
                "full_rank_relative_l2": ((whole - original).norm() / original.norm().clamp_min(1e-12)).item(),
                "split_decode_max_abs": (split - whole).abs().max().item(),
                "reset_max_abs": (reset - whole).abs().max().item(),
                "cache_bytes": payload_bytes, "atol": atol, "rtol": rtol, "passed": True}
    finally:
        uninstall(model)


def run_grid(model, factors, config, calibration, evaluation, output):
    output = Path(output)
    candidates = candidates_for(factors, config.rank_fractions)
    latent_dtype = getattr(torch, config.latent_dtype)
    latent_size = torch.empty((), dtype=latent_dtype).element_size()
    cost = config.sequence_length * latent_size
    native_size = next(model.parameters()).element_size()
    spectra = {unit_id(i, kind): triple[1].tolist() for i, kv in factors.items() for kind, triple in kv.items()}
    energy = energy_options(spectra, candidates, cost)
    print(f"Evaluating native model on {len(evaluation)} held-out blocks", flush=True)
    baseline, native_bytes = mean_nll(model, evaluation)
    rows = [{"condition": "uncompressed", "seed": None, "budget_fraction": 1.0,
             "mean_nll": baseline, "perplexity": math.exp(baseline), "cache_bytes": native_bytes}]
    for fraction in config.budget_fractions:
        # Respect native KV bytes even if latent and model element sizes differ.
        uniform = uniform_ranks(candidates, min(1.0, fraction * native_size / latent_size))
        budget = sum(r * cost for r in uniform.values())
        for condition, ranks in (("uniform", uniform), ("energy", allocate(energy, budget).ranks)):
            print(f"Evaluating {condition}: fraction={fraction}, byte cap={budget}", flush=True)
            loss, actual = mean_nll(model, evaluation, factors, ranks, latent_dtype)
            rows.append({"condition": condition, "seed": None, "budget_fraction": fraction,
                         "budget_bytes": budget, "cache_bytes": actual, "unused_bytes": budget - actual,
                         "mean_nll": loss, "perplexity": math.exp(loss),
                         "ppl_ratio": math.exp(loss - baseline), "ranks": ranks_from_units(ranks)})
    for seed in config.seeds:
        indices = random.Random(seed).sample(range(len(calibration)), config.calibration_sequences)
        selected = [calibration[i] for i in indices]
        calls = 0
        total_calls = 1 + sum(len(set(ranks)) - 1 for ranks in candidates.values())
        def evaluate(ranks):
            nonlocal calls
            calls += 1
            print(f"Calibration seed {seed}: sensitivity evaluation {calls}/{total_calls}", flush=True)
            loss = mean_nll(model, selected, factors, ranks, latent_dtype)[0]
            print(f"Calibration seed {seed}: evaluation {calls} mean NLL={loss:.6f}", flush=True)
            return loss
        control, sensitivity = measure_sensitivity(candidates, evaluate, cost)
        write_json(output / f"sensitivity_seed{seed}.json", {
            "seed": seed, "calibration_indices": indices, "full_rank_mean_nll": control,
            "units": {u: [vars(o) for o in opts] for u, opts in sensitivity.items()}})
        for fraction in config.budget_fractions:
            uniform = uniform_ranks(candidates, min(1.0, fraction * native_size / latent_size))
            budget = sum(r * cost for r in uniform.values())
            solution = allocate(sensitivity, budget)
            print(f"Evaluating loss_aware: seed={seed}, fraction={fraction}, byte cap={budget}", flush=True)
            loss, actual = mean_nll(model, evaluation, factors, solution.ranks, latent_dtype)
            rows.append({"condition": "loss_aware", "seed": seed, "budget_fraction": fraction,
                         "mean_nll": loss, "perplexity": math.exp(loss), "ppl_ratio": math.exp(loss - baseline),
                         "cache_bytes": actual, **solution.to_dict()})
    write_json(output / "metrics.json", {"config": config.to_dict(), "rows": rows})
    return rows


def read_blocks(path, sequence_length, vocab_size):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get("source") or not data.get("split") or not data.get("input_ids"):
        raise ValueError("Token JSON must contain source, split and nonempty input_ids")
    for block in data["input_ids"]:
        if not isinstance(block, list) or len(block) != sequence_length or any(type(t) is not int or not 0 <= t < vocab_size for t in block):
            raise ValueError("All token blocks must have sequence_length valid integer token IDs")
    return data


def run(args):
    from runner.environment import load_hf_token
    load_hf_token()
    config = ExperimentConfig.load(args.config)
    output = Path(args.output)
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty output directory to preserve existing results")
    print(f"Loading {config.model_id}@{config.revision} on {args.device}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(config.model_id, revision=config.revision,
                                                dtype=getattr(torch, config.dtype), attn_implementation="eager").to(args.device).eval()
    calibration = read_blocks(args.calibration, config.sequence_length, model.config.vocab_size)
    evaluation = read_blocks(args.evaluation, config.sequence_length, model.config.vocab_size)
    if len(calibration["input_ids"]) < config.calibration_sequences:
        raise ValueError("Not enough calibration blocks")
    if len(config.seeds) > 1 and len(calibration["input_ids"]) == config.calibration_sequences:
        raise ValueError("Multiple seeds require a calibration pool larger than one seed's sample")
    if set(map(tuple, calibration["input_ids"])) & set(map(tuple, evaluation["input_ids"])):
        raise ValueError("Calibration and evaluation blocks overlap")
    factor_dir = Path(args.factors) if args.factors else output / "factors"
    if args.factors:
        print(f"Loading factors from {factor_dir}", flush=True)
        factors, paths = load_factors(factor_dir, len(model.model.layers))
        manifest_path = factor_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        digest, hashes = factor_hash(paths)
        if manifest["model_id"] != config.model_id or manifest["revision"] != config.revision or manifest["factor_hash"] != digest or manifest["file_hashes"] != hashes:
            raise ValueError("Factor manifest model/revision/hash mismatch")
    else:
        print(f"Factorizing K/V projections into {factor_dir}", flush=True)
        factors, paths = factorize_model(model, factor_dir)
        digest, hashes = factor_hash(paths)
        write_json(factor_dir / "manifest.json", {"model_id": config.model_id, "revision": config.revision,
                                                 "factor_hash": digest, "file_hashes": hashes, "precision_svd": "float32"})
    ids = torch.tensor([evaluation["input_ids"][0][:32]], device=args.device)
    tolerance = 2e-5 if config.dtype == "float32" else 0.15
    # FP32 latent parity isolates adapter structure from deployment cache quantization.
    print("Verifying full-rank, cached decoding and reset parity", flush=True)
    parity = verify(model, factors, ids, atol=tolerance, rtol=tolerance)
    write_json(output / "parity.json", parity)
    with (output / "spectra.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(("unit", "index", "singular_value"))
        for i, kv in factors.items():
            for kind, triple in kv.items():
                writer.writerows((unit_id(i, kind), j, value) for j, value in enumerate(triple[1].tolist()))
    write_json(output / "manifest.json", {"config": config.to_dict(), "factor_hash": digest,
        "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
        "device": args.device, "model_geometry": model.config.to_dict(),
        "calibration": {"source": calibration["source"], "split": calibration["split"], "sha256": hashlib.sha256(Path(args.calibration).read_bytes()).hexdigest()},
        "evaluation": {"source": evaluation["source"], "split": evaluation["split"], "sha256": hashlib.sha256(Path(args.evaluation).read_bytes()).hexdigest()}})
    run_grid(model, factors, config, calibration["input_ids"], evaluation["input_ids"], output)
    write_json(output / "completion_status.json", {"status": "complete", "scope": "local-token-block experiment; external task benchmarks not run"})
    print(f"Completed experiment: {output}", flush=True)


def smoke(args):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=128, attention_dropout=0.0,
                      rope_parameters={"rope_type": "llama3", "rope_theta": 500000.0, "factor": 32.0,
                                       "low_freq_factor": 1.0, "high_freq_factor": 4.0,
                                       "original_max_position_embeddings": 64})
    cfg._attn_implementation = "eager"
    model = LlamaForCausalLM(cfg).eval()
    config = ExperimentConfig(model_id="random-tiny-llama", revision="0" * 40,
                               sequence_length=16, calibration_sequences=2,
                               dtype="float32", latent_dtype="float32", rank_fractions=(0.25, 0.5, 0.75, 1.0))
    blocks = torch.randint(0, cfg.vocab_size, (8, 16)).tolist()
    factors, _ = factorize_model(model)
    parity = verify(model, factors, torch.tensor(blocks[:2]))
    rows = run_grid(model, factors, config, blocks[:6], blocks[6:], args.output)
    report = {"scope": "random tiny Llama CPU validation; not pretrained quality measurements",
              "torch": torch.__version__, "transformers": transformers.__version__,
              "parity": parity, "experiment_rows": len(rows), "seeds": list(config.seeds),
              "conditions": sorted({r["condition"] for r in rows}),
              "all_allocations_within_budget": all(r.get("cache_bytes", 0) <= r.get("budget_bytes", float("inf")) for r in rows)}
    write_json(Path(args.output) / "smoke_report.json", report)
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    test = commands.add_parser("smoke", help="Download-free tiny random Llama validation on CPU")
    test.add_argument("--output", default="results/llama/smoke")
    test.set_defaults(func=smoke)
    real = commands.add_parser("run", help="Pinned pretrained experiment on local tokenized data")
    for flag in ("config", "calibration", "evaluation", "output"):
        real.add_argument("--" + flag, required=True)
    real.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    real.add_argument("--factors", help="Reuse a directory containing factors and manifest.json")
    real.set_defaults(func=run)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
