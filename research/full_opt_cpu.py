"""Full three-seed OPT-125M protocol, profiled before its long CPU sweep."""
import json
from pathlib import Path
import time

import torch

from data import load
from evaluation.nll import mean_nll
from opt.run import Experiment
from opt.lm import full_ranks
from research.common import environment, file_hash, write_json

CONFIG = Path("configs/research/opt125_full_cpu.json")


def run():
    torch.set_num_threads(6)
    torch.manual_seed(0)
    cfg = json.loads(CONFIG.read_text())
    out = Path(cfg["results_dir"])
    out.mkdir(parents=True,exist_ok=True)
    spec = {"config_sha256":file_hash(CONFIG),"threads":6,
            "model":"small-model full protocol; no 1.5B calibration equivalence claim"}
    if (out/"run_spec.json").exists() and json.loads((out/"run_spec.json").read_text()) != spec:
        raise ValueError("Full study specification changed")
    write_json(out/"run_spec.json",spec)
    # One scan of the pinned gzip rather than three independent seed scans.
    docs = [d for s in cfg["seeds"] for d in load.manifest(f"calibration_seed{s}")["documents"]]
    load._c4_texts(docs,"train_file")
    experiment = Experiment(cfg,"cpu")
    experiment.stage_manifest()
    experiment.stage_factors()
    experiment.stage_verify()
    profile_path = out/"cpu_forecast.json"
    if not profile_path.exists():
        seqs = load.calibration_sequences(experiment.tok,0,1024)[:4]
        lm = experiment.latent(full_ranks(experiment.grids))
        start = time.perf_counter()
        result = mean_nll(lm,seqs,1024)
        seconds = time.perf_counter()-start
        trials = sum(len(g[u])-1 for g in experiment.grids for u in ("k","v"))
        forecast = seconds/4*128*(trials+1)*len(cfg["seeds"])
        write_json(profile_path,{"four_document_seconds":seconds,"n_tokens":result["n_tokens"],
            "trials_per_seed":trials,"estimated_calibration_seconds":forecast,
            "estimated_calibration_days":forecast/86400,"environment":environment(),
            "caveat":"linear extrapolation; excludes task evaluation, thermal drift and interruptions"})
    for stage in ("sensitivity","allocate","evaluate","summary"):
        print("Starting full CPU stage: "+stage,flush=True)
        getattr(experiment,"stage_"+stage)()
    write_json(out/"completion.json",{"status":"completed_full_small_model_protocol",
               "calibration_documents_per_seed":128,"seeds":cfg["seeds"],
               "complete_wikitext_piqa_arc":True,"larger_checkpoint_protocol_complete":False})


if __name__=="__main__":
    run()
