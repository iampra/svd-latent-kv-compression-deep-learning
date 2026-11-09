"""Resumable, longer multi-sample GSM8K follow-up on CUDA."""
import argparse
import hashlib
import json
from pathlib import Path
import re

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM,AutoTokenizer

from adapters.latent_lm import LatentLM
from compression.svd import factor_hash
from evaluation.lm import HFCachedLM
from evaluation.half_cache import HalfStorageLM
from research.common import environment,file_hash,write_json
from research.cuda_runtime import require_cuda
from research.run_reasoning import DATASET,DATA_REVISION,prompt_and_target
from research.scoring import final_number,last_number
from research.verification import verify_latent_path
from runner.environment import load_hf_token
from runner.llama import load_factors


def sample_token(logits,temperature,top_p,generator):
    if temperature==0:
        return int(logits.argmax())
    if temperature<0 or not 0<top_p<=1:
        raise ValueError("Invalid sampling parameters")
    probabilities=torch.softmax(logits.float()/temperature,-1)
    ordered,indices=probabilities.sort(descending=True)
    ordered[(ordered.cumsum(-1)-ordered)>top_p]=0
    return int(indices[torch.multinomial(ordered,1,generator=generator)])


@torch.inference_mode()
def generate(lm,tok,prompt,cfg,seed):
    lm.reset()
    generator=torch.Generator(device=lm.device).manual_seed(seed)
    ids=torch.tensor([prompt],device=lm.device)
    out=lm.model(input_ids=ids,past_key_values=lm.cache,use_cache=True,logits_to_keep=1)
    lm.cache=out.past_key_values
    logits=out.logits[0,-1]
    tokens=[]
    stop="cap"
    eos=tok.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos])
    for _ in range(cfg["max_new_tokens"]):
        token=sample_token(logits,cfg["temperature"],cfg["top_p"],generator)
        if token in eos:
            stop="eos"
            break
        tokens.append(token)
        text=tok.decode(tokens,skip_special_tokens=True)
        if re.search(r"####\s*[-+]?\d[\d,]*(?:\.\d+)?\s*\n",text) or re.search(r"\\boxed\{[^}]+\}",text):
            stop="explicit_final"
            break
        logits=lm.step(torch.tensor([[token]],device=lm.device))[0,-1]
    text=tok.decode(tokens,skip_special_tokens=True)
    result={"text":text,"generated_tokens":len(tokens),"stop_reason":stop,
            "truncated":stop=="cap","strict_answer":final_number(text),"flexible_answer":last_number(text),"sampling_seed":seed}
    lm.reset()
    return result


def run(config_file):
    device=require_cuda()
    load_hf_token()
    cfg=json.loads(Path(config_file).read_text())
    if cfg["max_new_tokens"]<=0 or cfg["temperature"]<=0 or not 0<cfg["top_p"]<=1:
        raise ValueError("Multi-sample follow-up needs positive cap/temperature and valid top-p")
    if len(set(cfg["sampling_seeds"]))!=len(cfg["sampling_seeds"]):
        raise ValueError("Sampling seeds must be distinct")
    source_cfg=json.loads(Path(cfg["source_config"]).read_text())
    source=Path(source_cfg["output"])
    if not (source/"completion.json").exists():
        raise ValueError("Complete GPU source allocation study first")
    if json.loads((source/"run_spec.json").read_text())["config"]!=source_cfg:
        raise ValueError("Source allocation configuration changed")
    out=Path(cfg["output"])
    spec={"config":cfg,"source_config_sha256":file_hash(cfg["source_config"]),
          "source_results_sha256":file_hash(source/"results.json"),"dataset":DATASET,"data_revision":DATA_REVISION,
          "scoring":"strict explicit final and separately labeled flexible last number; cap failures retained"}
    if (out/"spec.json").exists() and json.loads((out/"spec.json").read_text())!=spec:
        raise ValueError("Reasoning configuration/source allocations changed")
    write_json(out/"spec.json",spec)
    tok=AutoTokenizer.from_pretrained(source_cfg["model_id"],revision=source_cfg["revision"])
    model=AutoModelForCausalLM.from_pretrained(source_cfg["model_id"],revision=source_cfg["revision"],
        dtype=torch.float32,attn_implementation="eager").to(device).eval()
    factors,paths=load_factors(source_cfg["factor_directory"],len(model.model.layers))
    digest,hashes=factor_hash(paths)
    provenance=json.loads((source/"factor_provenance.json").read_text())
    if digest!=provenance["factor_hash"] or hashes!=provenance["file_hashes"]:
        raise ValueError("Reasoning factor provenance mismatch")
    data_path=hf_hub_download(DATASET,"main/test-00000-of-00001.parquet",repo_type="dataset",revision=DATA_REVISION)
    all_rows=pq.read_table(data_path).to_pylist()
    examples=[]
    indices=cfg["indices"]
    if len(set(indices))!=len(indices) or set(indices)&{0,1,2,3}:
        raise ValueError("Use distinct predeclared questions excluding the inspected four-question pilot")
    for index in indices:
        row=all_rows[index]
        prompt,_,mode=prompt_and_target(tok,row["question"],row["answer"],"DeepSeek" in source_cfg["model_id"])
        examples.append({"index":index,"prompt":prompt,"gold":final_number(row["answer"]),"prompt_mode":mode,
                         "question_sha256":hashlib.sha256(row["question"].encode()).hexdigest()})
        if examples[-1]["gold"] is None:
            raise ValueError("Missing parsed gold answer; refusing to count None as correct")
    gate=verify_latent_path(model,factors,torch.tensor([examples[0]["prompt"][:32]],device=device))
    write_json(out/"verification.json",gate)
    if not gate["passed"]:
        raise ValueError("GPU reasoning numerical gate failed")
    write_json(out/"manifest.json",{"environment":environment(),"dataset_sha256":file_hash(data_path),"spec":spec,
        "examples":[{k:v for k,v in ex.items() if k!="prompt"} for ex in examples],
        "limitations":["fixed subset, not official full GSM8K", "model-specific prompting", "training contamination not excluded", "generation caps censor behavior"]})
    source_results=json.loads((source/"results.json").read_text())
    summary={}
    def evaluate(name,lm):
        path=out/"conditions"/(name+".json")
        saved=json.loads(path.read_text()) if path.exists() else {}
        for ex in examples:
            for draw,base_seed in enumerate(cfg["sampling_seeds"]):
                key=f"{ex['index']}:{draw}"
                if key in saved:
                    continue
                generated=generate(lm,tok,ex["prompt"],cfg,base_seed+ex["index"]*1009)
                saved[key]={"index":ex["index"],"draw":draw,"gold":ex["gold"],**generated,
                    "strict_correct":generated["strict_answer"]==ex["gold"],
                    "flexible_correct":generated["flexible_answer"]==ex["gold"]}
                write_json(path,saved)
                print(f"{name}: {len(saved)}/{len(examples)*len(cfg['sampling_seeds'])}",flush=True)
        expected={f"{i}:{d}" for i in indices for d in range(len(cfg["sampling_seeds"]))}
        if set(saved)!=expected:
            raise ValueError("Saved reasoning samples differ from fixed question/draw set")
        rows=list(saved.values())
        return {"n_questions":len(examples),"n_draws":len(rows),
            "strict_accuracy_under_cap":sum(r["strict_correct"] for r in rows)/len(rows),
            "flexible_accuracy_under_cap":sum(r["flexible_correct"] for r in rows)/len(rows),
            "truncated":sum(r["truncated"] for r in rows),
            "mean_generated_tokens":sum(r["generated_tokens"] for r in rows)/len(rows)}
    summary["uncompressed"]=evaluate("uncompressed",HFCachedLM(model))
    summary["half_storage"]=evaluate("half_storage",HalfStorageLM(model))
    lm=LatentLM(model,factors)
    try:
        for name in cfg["allocation_conditions"]:
            lm.set_ranks(source_results[name]["allocation"]["ranks_by_unit"])
            summary[name]=evaluate(name,lm)
    finally:
        lm.close()
    write_json(out/"results.json",summary)
    write_json(out/"completion.json",{"status":"completed_gpu_reasoning_followup","n_conditions":len(summary),
        "n_questions":len(examples),"samples_per_question":len(cfg["sampling_seeds"]),"official_full_gsm8k":False})


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config",required=True)
    run(parser.parse_args().config)
