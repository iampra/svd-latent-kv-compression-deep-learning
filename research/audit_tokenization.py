"""Check actual selected token sequences rather than assuming tokenizer mismatch."""

import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from research.common import file_hash, write_json
from research.run_text import selected_data
from runner.environment import load_hf_token


def sequence_hash(ids):
    return hashlib.sha256(json.dumps(ids.tolist(), separators=(",", ":")).encode()).hexdigest()


def run():
    load_hf_token()
    torch.set_num_threads(1)
    records = []
    sequences = []
    for name in ("math_parent_cpu.json", "deepseek_distill_cpu.json"):
        path = Path("configs/research")/name
        cfg = json.loads(path.read_text())
        tok = AutoTokenizer.from_pretrained(cfg["model_id"], revision=cfg["revision"])
        # Corpus tokenization is untruncated and is windowed before inference.
        # Suppress only the irrelevant full-corpus context-length warning.
        tok.model_max_length = 10**12
        cal, evaluation, provenance = selected_data(tok, cfg)
        records.append({"model_id": cfg["model_id"], "revision": cfg["revision"],
            "config_sha256": file_hash(path), "window_hashes": [sequence_hash(row) for row in evaluation],
            "calibration_hashes": {str(s): [sequence_hash(row) for row in tensor] for s, tensor in cal.items()},
            "provenance": provenance})
        sequences.append((cal, evaluation))
    equal_evaluation = torch.equal(sequences[0][1], sequences[1][1])
    equal_calibration = {str(s): torch.equal(sequences[0][0][s], sequences[1][0][s]) for s in sequences[0][0]}
    result = {"models": records, "selected_evaluation_ids_equal": equal_evaluation,
        "selected_calibration_ids_equal": equal_calibration,
        "scope": "exact selected token IDs; does not prove identical whole tokenizers, prompting or model configuration; not a causal training intervention"}
    write_json("results/research/tokenization_audit.json", result)
    print(json.dumps({"evaluation_ids_equal": equal_evaluation, "calibration_ids_equal": equal_calibration}))


if __name__ == "__main__":
    run()
