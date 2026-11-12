import argparse
import json

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from runner.llama import read_blocks, run
from schemas import ExperimentConfig


def test_local_checkpoint_experiment_and_factor_reuse(tmp_path):
    """Exercise the actual pretrained-run path using a saved random fixture."""
    torch.set_num_threads(1)
    torch.manual_seed(9)
    cfg = LlamaConfig(vocab_size=31, hidden_size=16, intermediate_size=24,
                       num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1)
    cfg._attn_implementation = "eager"
    checkpoint = tmp_path / "random-fixture"
    LlamaForCausalLM(cfg).eval().save_pretrained(checkpoint)
    config = ExperimentConfig(model_id=str(checkpoint), revision="0" * 40,
                               sequence_length=8, calibration_sequences=1, seeds=(0, 1),
                               budget_fractions=(0.5,), dtype="float32", latent_dtype="float32",
                               rank_fractions=(0.5, 1.0))
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config.to_dict()), encoding="utf-8")
    calibration = tmp_path / "calibration.json"
    evaluation = tmp_path / "evaluation.json"
    calibration.write_text(json.dumps({"source": "random fixture", "split": "calibration", "input_ids": [[i] * 8 for i in (5, 6, 7)]}), encoding="utf-8")
    evaluation.write_text(json.dumps({"source": "random fixture", "split": "evaluation", "input_ids": [[8] * 8]}), encoding="utf-8")
    output = tmp_path / "first"
    args = argparse.Namespace(config=config_path, calibration=calibration, evaluation=evaluation,
                              output=output, device="cpu", factors=None)
    run(args)
    metrics = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert len(metrics["rows"]) == 5
    assert {r["condition"] for r in metrics["rows"]} == {"uncompressed", "uniform", "energy", "loss_aware"}
    assert all(r["cache_bytes"] <= r.get("budget_bytes", r["cache_bytes"]) for r in metrics["rows"])
    assert json.loads((output / "parity.json").read_text(encoding="utf-8"))["passed"]
    assert (output / "completion_status.json").exists()
    args.output = tmp_path / "reuse"
    args.factors = output / "factors"
    run(args)
    assert json.loads((args.output / "metrics.json").read_text(encoding="utf-8")) == metrics
    with pytest.raises(ValueError, match="empty output"):
        run(args)
    args.output = tmp_path / "tampered"
    factor = args.factors / "L00_k.pt"
    factor.write_bytes(factor.read_bytes() + b"tamper")
    with pytest.raises(ValueError, match="manifest model/revision/hash mismatch"):
        run(args)


def test_token_validation(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"source": "test", "split": "test", "input_ids": [[0, 40]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="valid integer token IDs"):
        read_blocks(path, 2, 31)
