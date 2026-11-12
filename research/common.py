import hashlib
import json
from pathlib import Path
import platform
import subprocess

import numpy as np


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def environment():
    import torch
    import transformers
    result={"python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "platform": platform.platform(),
            "torch_threads": torch.get_num_threads(), "cuda": torch.cuda.is_available(),
            "git_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
            "git_dirty": bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())}
    if torch.cuda.is_available():
        result.update(gpu=torch.cuda.get_device_name(),cuda_runtime=torch.version.cuda,
                      total_vram_bytes=torch.cuda.get_device_properties(0).total_memory,
                      tf32=torch.backends.cuda.matmul.allow_tf32)
    return result


def paired_interval(reference, trial, seed=20261025, repetitions=5000):
    """Descriptive paired bootstrap across aligned evaluation units, not tokens.

    Windows from a fixed corpus are not guaranteed independent; this interval
    is conditional on the selected sample, not a population or seed-level CI.
    """
    reference, trial = np.asarray(reference, dtype=float), np.asarray(trial, dtype=float)
    if reference.shape != trial.shape or reference.ndim != 1 or not len(reference):
        raise ValueError("Supply aligned nonempty per-unit means")
    delta = trial - reference
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite observations")
    rng = np.random.default_rng(seed)
    boot = delta[rng.integers(0, len(delta), (repetitions, len(delta)))].mean(1)
    return {"mean_delta_nll": float(delta.mean()), "n_evaluation_units": len(delta),
            "descriptive_bootstrap_95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "bootstrap_seed": seed, "bootstrap_repetitions": repetitions,
            "interpretation": "conditional descriptive interval; fixed corpus windows may be dependent; no population significance claim"}
