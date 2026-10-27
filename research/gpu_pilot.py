"""Pretrained CUDA correctness and measured calibration throughput before full sweeps."""
import argparse
import gc
import json
from pathlib import Path
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from adapters.latent_lm import LatentLM
from data import load
from evaluation.nll import mean_nll
from research.common import environment, file_hash, write_json
from research.verification import verify_latent_path
from runner.environment import load_hf_token
from runner.llama import factorize_model, candidates_for


PROFILES={
    "qwen05":("Qwen/Qwen2.5-0.5B","060db6499f32faf8b98477b0a26969ef7d8b9987"),
    "math15":("Qwen/Qwen2.5-Math-1.5B","4a83ca6e4526a4f2da3aa259ec36c259f66b2ab2"),
    "distill15":("deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B","ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"),
}


@torch.inference_mode()
def run(profile):
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; GPU pilot will not silently run on CPU")
    load_hf_token()
    torch.set_num_threads(6)
    torch.manual_seed(0)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    model_id,revision=PROFILES[profile]
    out=Path("results/research/brev-gpu")/profile
    out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(model_id,revision=revision)
    docs=load.manifest("calibration_seed0")["documents"][:4]
    seqs=load.doc_sequences(tok,load._c4_texts(docs,"train_file"),1024)
    model=AutoModelForCausalLM.from_pretrained(model_id,revision=revision,dtype=torch.float32,
                                             attn_implementation="eager").to("cuda").eval()
    factors,_=factorize_model(model)
    gate=verify_latent_path(model,factors,seqs[:1,:32].to("cuda"))
    write_json(out/"verification.json",gate)
    if not gate["passed"]:
        raise RuntimeError("CUDA numerical gate failed; stop and retain evidence")
    candidates=candidates_for(factors,[i/8 for i in range(1,9)])
    full={u:max(grid) for u,grid in candidates.items()}
    lm=LatentLM(model,factors)
    timings={}
    try:
        for label,ranks in (("full",full),("half",{u:r//2 for u,r in full.items()})):
            lm.set_ranks(ranks)
            mean_nll(lm,seqs[:1],1024)  # untimed warmup
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter()
            result=mean_nll(lm,seqs,1024)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            timings[label]={"seconds_four_documents":seconds,"tokens_per_second":result["n_tokens"]/seconds,
                "mean_nll":result["mean_nll"],"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated(),
                "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved()}
    finally:
        lm.close()
    trials=sum(len(grid)-1 for grid in candidates.values())
    forecast=timings["full"]["seconds_four_documents"]/4*128*(trials+1)*3
    write_json(out/"pilot.json",{"model_id":model_id,"revision":revision,"dtype":"float32",
        "gpu":torch.cuda.get_device_name(),"vram_bytes":torch.cuda.get_device_properties(0).total_memory,
        "tf32":False,"calibration_manifest_sha256":file_hash("data/manifests/calibration_seed0.json"),
        "calibration_document_ids":[d["id"] for d in docs],"timings":timings,
        "estimated_full_calibration_hours":forecast/3600,"reduced_trials_per_seed":trials,
        "forecast_caveat":"linear extrapolation, excludes benchmark evaluation and setup; not a CPU/GPU speedup measurement",
        "environment":environment()})
    print(json.dumps({"profile":profile,"estimated_full_calibration_hours":forecast/3600,"timings":timings}),flush=True)
    del lm,model,factors
    gc.collect()
    torch.cuda.empty_cache()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--profile",choices=PROFILES,default="qwen05")
    run(parser.parse_args().profile)
