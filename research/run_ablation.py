"""Post hoc, fully reported diagnostic of the Math-parent 75% reversal."""

import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from adapters.latent_lm import LatentLM
from allocation import RankOption, allocate
from compression.svd import factor_hash
from evaluation.nll import mean_nll
from research.common import environment, file_hash, paired_interval, write_json
from research.run_text import selected_data, record_nll
from runner.environment import load_hf_token
from runner.llama import load_factors


def run():
    load_hf_token()
    hf_logging.disable_progress_bar()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    cfg = json.loads(Path("configs/research/math_parent_cpu.json").read_text())
    source = Path(cfg["output"])
    out = Path("results/research/math-parent-budget75-ablation")
    out.mkdir(parents=True, exist_ok=True)
    spec = {"source_results_sha256": file_hash(source/"results.json"), "model_id": cfg["model_id"],
            "revision": cfg["revision"], "budget": .75, "seeds": [0, 1, 2],
            "rules": ["clip_negative", "floor_half"], "status": "post_hoc_exploratory_after_primary_outcomes"}
    if (out/"spec.json").exists() and json.loads((out/"spec.json").read_text()) != spec:
        raise ValueError("Ablation specification mismatch")
    write_json(out/"spec.json", spec)
    if (out/"completion.json").exists():
        return
    original = json.loads((source/"results.json").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"],
        dtype=torch.float32, attn_implementation="eager").eval()
    factors, paths = load_factors(cfg["factor_directory"], len(model.model.layers))
    digest, hashes = factor_hash(paths)
    if digest != json.loads((source/"factor_provenance.json").read_text())["factor_hash"]:
        raise ValueError("Ablation factor hash mismatch")
    calibration, evaluation, provenance = selected_data(tok, cfg)
    write_json(out/"manifest.json", {"spec": spec, "environment": environment(), "data": provenance,
        "factor_hash": digest, "file_hashes": hashes, "source_verification_sha256": file_hash(source/"verification.json"),
        "interpretation": "same checkpoint/factors and independent cache reset; exploratory allocation-rule intervention"})
    gate = json.loads((source/"verification.json").read_text())
    if not gate["passed"]:
        raise ValueError("Source numerical control failed")
    write_json(out/"verification.json", {"passed": True, "reused_source_control": True,
        "source": (source/"verification.json").as_posix(), "sha256": file_hash(source/"verification.json")})
    results = {"uncompressed": original["uncompressed"]}
    lm = LatentLM(model, factors)
    try:
        for seed in spec["seeds"]:
            sensitivity = json.loads((source/f"sensitivity_seed{seed}.json").read_text())
            for rule in spec["rules"]:
                name = f"{rule}_seed{seed}"
                path = out/"metrics"/f"{name}.json"
                if path.exists():
                    results[name] = json.loads(path.read_text())
                    continue
                print("Post hoc ablation: "+name, flush=True)
                options = {}
                for unit, row in sensitivity["units"].items():
                    full = max(map(int, row))
                    options[unit] = [RankOption(int(r), int(r)*4,
                        max(0., v["delta_nll"]) if rule == "clip_negative" else v["delta_nll"])
                        for r, v in row.items() if rule != "floor_half" or int(r) >= full//2]
                target = original["energy_b75"]["allocation"]["bytes_per_token"]
                solution = allocate(options, target, exact=True)
                lm.set_ranks(solution.ranks)
                result = record_nll(lm, evaluation, cfg["chunk_size"])
                if result["cache_bytes"] != target*cfg["sequence_length"]:
                    raise AssertionError("Ablation byte budget mismatch")
                joint = mean_nll(lm, calibration[seed], cfg["chunk_size"])["mean_nll"]
                result.update(condition=name, allocation={"ranks_by_unit": solution.ranks,
                    "bytes_per_token": target, "diagnostic_objective": solution.objective},
                    observed_calibration_delta_nll=joint-sensitivity["baseline_nll"],
                    delta_vs_original_loss_nll=result["mean_nll"]-original[f"loss_b75_seed{seed}"]["mean_nll"],
                    delta_vs_energy_nll=result["mean_nll"]-original["energy_b75"]["mean_nll"],
                    comparison_to_original=paired_interval(original[f"loss_b75_seed{seed}"]["per_window_mean_nll"],result["per_window_mean_nll"]))
                results[name] = result
                write_json(path, result)
    finally:
        lm.close()
    write_json(out/"results.json", results)
    write_json(out/"completion.json", {"status": "completed_post_hoc_allocation_diagnostic", "confirmatory": False})
    print("Post hoc allocation diagnostic complete", flush=True)


if __name__ == "__main__":
    run()
