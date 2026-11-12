"""Export fixed allocations without duplicating the large model trunk."""
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM
from transformers.utils import logging

from adapters.static_latent import export_bundle
from compression.svd import factor_hash
from research.common import environment, file_hash, write_json
from runner.environment import load_hf_token
from runner.llama import load_factors

BUNDLE = Path("artifacts/static_inference/math-parent")
OUT = Path("results/research/static-deployment")


def run():
    load_hf_token()
    torch.set_num_threads(6)
    logging.disable_progress_bar()
    cfg = json.loads(Path("configs/research/math_parent_cpu.json").read_text())
    source = Path(cfg["output"])
    previous = json.loads((source/"results.json").read_text())
    allocations = {name:previous[name]["allocation"]["ranks_by_unit"] for name in ("energy_b50","loss_b50_seed0")}
    if (BUNDLE/"manifest.json").exists():
        manifest = json.loads((BUNDLE/"manifest.json").read_text())
        for name, expected in manifest["file_hashes"].items():
            if file_hash(BUNDLE/name) != expected:raise ValueError("Bundle hash mismatch")
        print("Existing bundle hashes verified",flush=True)
    else:
        print("Loading pinned Math parent for one-time shared-trunk export",flush=True)
        model = AutoModelForCausalLM.from_pretrained(cfg["model_id"],revision=cfg["revision"],
            dtype=torch.float32,attn_implementation="eager").eval()
        factors, paths = load_factors(cfg["factor_directory"],len(model.model.layers))
        digest, hashes = factor_hash(paths)
        if digest != json.loads((source/"factor_provenance.json").read_text())["factor_hash"]:
            raise ValueError("Source factors changed")
        full = {f"L{i:02d}_{kind}":len(t[1]) for i,kv in factors.items() for kind,t in kv.items()}
        manifest = export_bundle(model,factors,{**allocations,"full_rank":full},BUNDLE,
            {"model_id":cfg["model_id"],"revision":cfg["revision"],"factor_hash":digest,
             "source_results_sha256":file_hash(source/"results.json"),"environment":environment()})
        del model, factors
        gc.collect()
    write_json(OUT/"bundle_manifest.json",manifest)
    print("Shared-trunk export complete",flush=True)


if __name__=="__main__":run()
