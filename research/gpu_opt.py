"""Run the existing OPT protocol on CUDA, never silently on CPU."""
import argparse
import json
from pathlib import Path
import torch

from opt.run import Experiment, STAGES
from research.common import write_json
from research.cuda_runtime import require_cuda,hardware


def run(config_file):
    device=require_cuda()
    torch.set_num_threads(6)
    torch.manual_seed(0)
    cfg=json.loads(Path(config_file).read_text())
    if not cfg["results_dir"].startswith("results/research/gpu/"):
        raise ValueError("GPU OPT results need their own results/research/gpu directory")
    out=Path(cfg["results_dir"])
    spec={"config":cfg,"device":str(device)}
    if (out/"run_spec.json").exists() and json.loads((out/"run_spec.json").read_text())!=spec:
        raise ValueError("GPU OPT specification mismatch")
    write_json(out/"run_spec.json",spec)
    from data import load
    docs=[d for s in cfg["seeds"] for d in load.manifest(f"calibration_seed{s}")["documents"]]
    load._c4_texts(docs,"train_file")
    exp=Experiment(cfg,str(device))
    for stage in STAGES:
        getattr(exp,"stage_"+stage)()
    write_json(out/"completion.json",{"status":"completed_gpu_opt_protocol","metrics":17,"hardware":hardware()})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    run(parser.parse_args().config)
