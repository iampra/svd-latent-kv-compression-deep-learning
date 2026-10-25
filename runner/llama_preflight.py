"""Shared preflight for the Bash and Windows PowerShell launchers."""

import argparse
import importlib.metadata
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("device")
    parser.add_argument("calibration")
    parser.add_argument("evaluation")
    parser.add_argument("destination")
    parser.add_argument("models", nargs="+", choices=("1b", "3b"))
    args = parser.parse_args()
    for package, expected in (("torch", "2.10.0"), ("transformers", "5.1.0"), ("pytest", "8.4.2")):
        actual = importlib.metadata.version(package)
        if actual.split("+")[0] != expected:
            raise SystemExit(f"Expected {package}=={expected}, found {actual}; install requirements-llama.txt in your environment")

    import torch
    from runner.llama import read_blocks
    from schemas import ExperimentConfig

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise SystemExit("CUDA is unavailable. Install a compatible CUDA Torch build or select CPU.")
        torch.cuda.set_device(torch.device(device))
        if not torch.cuda.is_bf16_supported():
            raise SystemExit("This CUDA device does not support the pinned BF16 configuration; select CPU or prepare an explicit alternate config.")
        memory = torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30
        print(f"GPU: {torch.cuda.get_device_name()} ({memory:.1f} GiB)")
    elif device == "cpu":
        print("CPU selected: generated configs use FP32 model and latent cache.")
    else:
        raise SystemExit(f"Invalid device: {device}")

    root = Path(args.destination)
    (root / "configs").mkdir(parents=True, exist_ok=True)
    for model in args.models:
        config = ExperimentConfig.load(f"configs/llama/{model}.json")
        calibration = read_blocks(args.calibration, config.sequence_length, 2**63)
        evaluation = read_blocks(args.evaluation, config.sequence_length, 2**63)
        if len(calibration["input_ids"]) <= config.calibration_sequences:
            raise SystemExit(f"Supply more than {config.calibration_sequences} calibration blocks for distinct seed samples")
        if set(map(tuple, calibration["input_ids"])) & set(map(tuple, evaluation["input_ids"])):
            raise SystemExit("Calibration and evaluation blocks overlap")
        resolved = config.to_dict()
        if device == "cpu":
            resolved.update(dtype="float32", latent_dtype="float32")
        (root / "configs" / f"{model}.json").write_text(json.dumps(resolved, indent=2) + "\n", encoding="utf-8")
        print(f"{model}: {config.model_id}@{config.revision}; calibration pool={len(calibration['input_ids'])}, evaluation blocks={len(evaluation['input_ids'])}")
    (root / "device.txt").write_text(device + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
