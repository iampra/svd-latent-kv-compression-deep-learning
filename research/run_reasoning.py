"""Bounded actual GSM8K probes; report truncation rather than hiding failures."""

import argparse
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path
import re
import time

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

from adapters.latent_lm import LatentLM
from evaluation.lm import HFCachedLM
from research.common import environment, file_hash, write_json
from runner.environment import load_hf_token
from runner.llama import load_factors
from compression.svd import factor_hash

DATASET = "openai/gsm8k"
DATA_REVISION = "740312add88f781978c0658806c59bc2815b9866"


def normalize_number(text):
    try:
        return str(Decimal(text.replace(",", "").strip()).normalize())
    except InvalidOperation:
        return None


def final_number(text):
    matches = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if not matches:
        matches = re.findall(r"\\boxed\{\s*([-+]?\d[\d,]*(?:\.\d+)?)\s*\}", text)
    return normalize_number(matches[-1]) if matches else None


def prompt_and_target(tok, question, answer, distill):
    instruction = "Solve the problem. Give a short calculation and end with a line formatted as #### <number>.\n\n" + question
    if distill and tok.chat_template:
        prompt = tok.apply_chat_template([{"role": "user", "content": instruction}], tokenize=False, add_generation_prompt=True)
        if not prompt.endswith("<think>\n"):
            prompt += "<think>\n"
        derivation, gold = answer.rsplit("####", 1)
        target = derivation.strip() + "\n</think>\n\n#### " + gold.strip()
        mode = "native distill chat template plus recommended think prefix"
    else:
        prompt = "Question: " + instruction + "\nAnswer: "
        target = answer
        mode = "plain base-model question/answer prefix"
    return tok(prompt, add_special_tokens=False).input_ids, tok(target, add_special_tokens=False).input_ids, mode


@torch.inference_mode()
def likelihood(lm, prompt, target):
    full_target_tokens = len(target)
    target = target[:128]
    ids = torch.tensor([prompt + target])
    lm.reset()
    logits = lm.step(ids)[0, len(prompt)-1:len(prompt)-1+len(target)].float()
    loss = float(F.cross_entropy(logits, torch.tensor(target)))
    lm.reset()
    return {"mean_nll": loss, "answer_target_tokens": len(target),
            "full_target_tokens": full_target_tokens, "target_truncated": full_target_tokens > len(target)}


@torch.inference_mode()
def generate(lm, tok, prompt, limit):
    lm.reset()
    logits = lm.step(torch.tensor([prompt]))[0, -1]
    tokens = []
    stopped = False
    for _ in range(limit):
        token = int(logits.argmax())
        if token == tok.eos_token_id:
            stopped = True
            break
        tokens.append(token)
        text = tok.decode(tokens, skip_special_tokens=True)
        # Wait for a completed final-answer line or closed box, not the first
        # numeric token (which could be only part of a multi-token number).
        if re.search(r"####\s*[-+]?\d[\d,]*(?:\.\d+)?\s*\n", text) or re.search(r"\\boxed\{[^}]+\}", text):
            stopped = True
            break
        logits = lm.step(torch.tensor([[token]]))[0, -1]
    text = tok.decode(tokens, skip_special_tokens=True)
    lm.reset()
    return {"text": text, "generated_tokens": len(tokens), "generation_limit": limit,
            "stopped_before_cap": stopped, "truncated": not stopped,
            "parsed_final_answer": final_number(text) if stopped else None}


def run(config_file, output):
    load_hf_token()
    hf_logging.disable_progress_bar()
    torch.set_num_threads(4)
    torch.manual_seed(0)
    cfg = json.loads(Path(config_file).read_text())
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    spec = {"model_id": cfg["model_id"], "revision": cfg["revision"], "dataset": DATASET,
        "data_revision": DATA_REVISION, "test_indices": [0, 1, 2, 3], "likelihood_target_cap": 128,
        "generation_conditions": ["uncompressed", "loss_b50_seed0"], "generation_cap": 128,
        "extended_cap": 512, "extended_indices": [0],
        "source_config_sha256": file_hash(config_file),
        "surrogate_diagnostic": "all nine original loss allocations on their original calibration sample",
        "scope": "small deterministic probe; neither full GSM8K pass@1 nor a causal distillation comparison"}
    if (out / "spec.json").exists() and json.loads((out / "spec.json").read_text()) != spec:
        raise ValueError("Reasoning probe specification mismatch")
    write_json(out / "spec.json", spec)
    if (out / "completion.json").exists():
        print("Completed reasoning probe already exists", flush=True)
        return
    original_results = json.loads((Path(cfg["output"]) / "results.json").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
    model = AutoModelForCausalLM.from_pretrained(cfg["model_id"], revision=cfg["revision"],
        dtype=torch.float32, attn_implementation="eager").eval()
    data_file = hf_hub_download(DATASET, "main/test-00000-of-00001.parquet", repo_type="dataset", revision=DATA_REVISION)
    rows = pq.read_table(data_file).to_pylist()
    examples = []
    for i in spec["test_indices"]:
        prompt, target, mode = prompt_and_target(tok, rows[i]["question"], rows[i]["answer"], "DeepSeek" in cfg["model_id"])
        examples.append({"index": i, "prompt": prompt, "target": target, "prompt_mode": mode,
                         "gold": final_number(rows[i]["answer"]), "question_sha256": __import__('hashlib').sha256(rows[i]["question"].encode()).hexdigest()})
    write_json(out / "manifest.json", {"spec": spec, "environment": environment(), "dataset_sha256": file_hash(data_file),
        "source_allocation_results_sha256": file_hash(Path(cfg["output"]) / "results.json"),
        "examples": [{k: ex[k] for k in ("index", "prompt_mode", "gold", "question_sha256")} for ex in examples],
        "limitations": ["four selected questions", "generation cap can censor reasoning", "model-specific prompting/config/tokenizer confound between-model comparisons", "public benchmark training contamination is not independently excluded"]})
    def evaluate(name, lm):
        path = out / "conditions" / f"{name}.json"
        if path.exists():
            return json.loads(path.read_text())
        print("Reasoning probe: " + name, flush=True)
        result = {"condition": name, "likelihood": [], "generation": [], "extended_generation": []}
        for ex in examples:
            result["likelihood"].append({"index": ex["index"], **likelihood(lm, ex["prompt"], ex["target"])})
            if name in spec["generation_conditions"]:
                generated = generate(lm, tok, ex["prompt"], spec["generation_cap"])
                result["generation"].append({"index": ex["index"], "gold": ex["gold"],
                    "correct": generated["parsed_final_answer"] == ex["gold"], **generated})
                if ex["index"] in spec["extended_indices"]:
                    generated = generate(lm, tok, ex["prompt"], spec["extended_cap"])
                    result["extended_generation"].append({"index": ex["index"], "gold": ex["gold"],
                        "correct": generated["parsed_final_answer"] == ex["gold"], **generated})
        result["mean_answer_nll"] = sum(r["mean_nll"] for r in result["likelihood"])/len(examples)
        if result["generation"]:
            result["exact_match_under_cap"] = sum(r["correct"] for r in result["generation"])/len(examples)
            result["truncated_generations"] = sum(r["truncated"] for r in result["generation"])
        write_json(path, result)
        return result
    results = {"uncompressed": evaluate("uncompressed", HFCachedLM(model))}
    factors, paths = load_factors(cfg["factor_directory"], len(model.model.layers))
    factor_manifest = json.loads((Path(cfg["factor_directory"]) / "manifest.json").read_text())
    digest, hashes = factor_hash(paths)
    if digest != factor_manifest["factor_hash"] or hashes != factor_manifest["file_hashes"]:
        raise ValueError("Reasoning probe factor hashes differ from primary run")
    lm = LatentLM(model, factors)
    try:
        for name in ("uniform_b50", "energy_b50", "loss_b50_seed0", "loss_b50_seed1", "loss_b50_seed2"):
            lm.set_ranks(original_results[name]["allocation"]["ranks_by_unit"])
            results[name] = evaluate(name, lm)
        from research.run_text import selected_data
        from evaluation.nll import mean_nll
        calibration, _, _ = selected_data(tok, cfg)
        diagnostic_path = out / "surrogate_diagnostic.json"
        diagnostic = json.loads(diagnostic_path.read_text()) if diagnostic_path.exists() else {}
        for seed, sequences in calibration.items():
            original_sensitivity = json.loads((Path(cfg["output"]) / f"sensitivity_seed{seed}.json").read_text())
            for budget in cfg["budgets"]:
                name = f"loss_b{round(budget*100)}_seed{seed}"
                if name in diagnostic:
                    continue
                allocation = original_results[name]["allocation"]
                lm.set_ranks(allocation["ranks_by_unit"])
                joint = mean_nll(lm, sequences, cfg["chunk_size"])["mean_nll"]
                observed = joint-original_sensitivity["baseline_nll"]
                predicted = allocation["predicted_additive_delta_nll"]
                diagnostic[name] = {"predicted_additive_calibration_delta_nll": predicted,
                    "observed_joint_calibration_delta_nll": observed,
                    "interaction_residual": observed-predicted,
                    "heldout_delta_nll": original_results[name]["mean_nll"]-original_results["uncompressed"]["mean_nll"],
                    "interpretation": "descriptive post-allocation diagnostic; residual includes nonlinear interactions and numerical effects"}
                write_json(diagnostic_path, diagnostic)
    finally:
        lm.close()
    write_json(out / "results.json", results)
    write_json(out / "completion.json", {"status": "completed_bounded_reasoning_probe", "full_gsm8k_complete": False})
    print("Reasoning probe complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    run(args.config, args.output)
