"""Fresh-process CUDA memory and latency probes for static deployment."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from adapters.latent_lm import LatentLM
from adapters.static_latent import StaticLatentLM
from compression.svd import factor_hash
from data import load
from evaluation.lm import HFCachedLM
from evaluation.half_cache import HalfStorageLM
from research.common import environment,file_hash,write_json
from research.cuda_runtime import require_cuda,synchronize
from research.verification import difference
from runner.llama import load_factors

CONDITIONS=("native","half_storage","energy_b50","loss_b50_seed0")


@torch.inference_mode()
def child(config_file,condition,context,repeat):
    device=require_cuda()
    from runner.environment import load_hf_token
    load_hf_token()
    cfg=json.loads(Path(config_file).read_text())
    source_cfg=json.loads(Path(cfg["source_config"]).read_text())
    source=Path(source_cfg["output"])
    if not (source/"completion.json").exists():
        raise ValueError("Complete source GPU quality/allocation run first")
    if json.loads((source/"run_spec.json").read_text())["config"]!=source_cfg:
        raise ValueError("Source allocation configuration changed")
    tok=AutoTokenizer.from_pretrained(source_cfg["model_id"],revision=source_cfg["revision"])
    tok.model_max_length=10**12
    ids=load.wikitext2_windows(tok,seq_len=context,max_windows=1).to(device)
    model=AutoModelForCausalLM.from_pretrained(source_cfg["model_id"],revision=source_cfg["revision"],
        dtype=torch.float32,attn_implementation="eager").to(device).eval()
    if context+cfg["decode_tokens"]>model.config.max_position_embeddings:
        raise ValueError("Memory workload exceeds checkpoint context limit")
    controls={"source_verification_sha256":file_hash(source/"verification.json")}
    if not json.loads((source/"verification.json").read_text())["passed"]:
        raise ValueError("Source numerical gate failed")
    if condition in ("native","half_storage"):
        lm=(HFCachedLM if condition=="native" else HalfStorageLM)(model)
    else:
        factors,paths=load_factors(source_cfg["factor_directory"],len(model.model.layers))
        digest,hashes=factor_hash(paths)
        expected=json.loads((source/"factor_provenance.json").read_text())
        if digest!=expected["factor_hash"] or hashes!=expected["file_hashes"]:
            raise ValueError("Memory factor provenance mismatch")
        ranks=json.loads((source/"results.json").read_text())[condition]["allocation"]["ranks_by_unit"]
        flexible=LatentLM(model,factors)
        flexible.set_ranks(ranks)
        reference=flexible.step(ids[:,:32]).float().cpu()
        flexible.close()
        del flexible
        lm=StaticLatentLM(model,ranks,factors)
        actual=lm.step(ids[:,:32]).float().cpu()
        controls.update(difference(actual,reference))
        write_json(Path(cfg["output"])/"controls"/f"{condition}-T{context}-r{repeat}.json",controls)
        if controls["max_abs"]>5e-4 or controls["relative_l2"]>1e-5:
            raise ValueError("Static/flexible CUDA numerical gate failed")
        del factors,reference,actual
    lm.reset()
    def workload(tokens,steps):
        out=lm.model(input_ids=tokens,past_key_values=lm.cache,use_cache=True,logits_to_keep=1)
        lm.cache=out.past_key_values
        for _ in range(steps):
            nxt=out.logits[:,-1:].argmax(-1)
            out=lm.model(input_ids=nxt,past_key_values=lm.cache,use_cache=True,logits_to_keep=1)
            lm.cache=out.past_key_values
    workload(ids[:,:32],2)
    lm.reset()
    synchronize(device)
    torch.cuda.empty_cache()
    baseline=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    start=time.perf_counter()
    workload(ids,cfg["decode_tokens"])
    synchronize(device)
    result={"condition":condition,"context":context,"repeat":repeat,
        "seconds":time.perf_counter()-start,"baseline_cuda_allocated":baseline,
        "peak_cuda_allocated":torch.cuda.max_memory_allocated(),
        "peak_cuda_reserved":torch.cuda.max_memory_reserved(),"final_cache_bytes":lm.cache_bytes(),
        "metadata_bytes":lm.cache.metadata_byte_count() if hasattr(lm.cache,"metadata_byte_count") else 0,
        "controls":controls,"environment":environment(),
        "interpretation":"CUDA allocator memory, not nvidia-smi whole-device usage; model loading excluded; static prefixes trimmed"}
    write_json(Path(cfg["output"])/f"{condition}-T{context}-r{repeat}.json",result)


def run(config_file):
    require_cuda()
    cfg=json.loads(Path(config_file).read_text())
    out=Path(cfg["output"])
    spec={"config":cfg,"source_results_sha256":file_hash(Path(json.loads(Path(cfg["source_config"]).read_text())["output"])/"results.json")}
    if (out/"spec.json").exists() and json.loads((out/"spec.json").read_text())!=spec:
        raise ValueError("Memory specification changed")
    write_json(out/"spec.json",spec)
    for repeat in range(cfg["repeats"]):
        for context in cfg["contexts"]:
            order=list(CONDITIONS)
            order=order[repeat%len(order):]+order[:repeat%len(order)]
            for condition in order:
                path=out/f"{condition}-T{context}-r{repeat}.json"
                if path.exists():
                    continue
                subprocess.run([sys.executable,"-m","research.gpu_memory","--config",str(config_file),
                    "--child",condition,"--context",str(context),"--repeat",str(repeat)],check=True)
    n=len(CONDITIONS)*len(cfg["contexts"])*cfg["repeats"]
    write_json(out/"completion.json",{"status":"completed_cuda_memory_probes","n_probes":n})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    parser.add_argument("--child",choices=CONDITIONS)
    parser.add_argument("--context",type=int)
    parser.add_argument("--repeat",type=int)
    args=parser.parse_args()
    child(args.config,args.child,args.context,args.repeat) if args.child else run(args.config)
