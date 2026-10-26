"""Pretrained gates and full held-out evaluation of fixed static allocations."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from transformers.utils import logging

from adapters.static_latent import load_bundle, StaticLatentLM, tensor_payload
from adapters.latent_lm import LatentLM
from data import load
from evaluation.lm import HFCachedLM
from evaluation.nll import token_logprobs
from research.common import environment, file_hash, write_json, paired_interval
from research.export_static import BUNDLE, OUT
from research.windows_memory import process_memory
from runner.llama import load_factors


def setup():
    torch.set_num_threads(6)
    torch.manual_seed(0)
    logging.disable_progress_bar()


def windows():
    manifest=json.loads((BUNDLE/"manifest.json").read_text())
    src=manifest["provenance"]
    tok=AutoTokenizer.from_pretrained(src["model_id"],revision=src["revision"])
    tok.model_max_length=10**12
    return load.wikitext2_windows(tok,seq_len=1024)


def lm_for(condition):
    if condition=="half_storage":
        from evaluation.half_cache import HalfStorageLM
        model,_=load_bundle(BUNDLE,"native")
        return HalfStorageLM(model)
    model, info=load_bundle(BUNDLE,"native" if condition=="flexible" else condition)
    if condition=="native":return HFCachedLM(model)
    if condition=="flexible":
        factors,_=load_factors("factors/research/math-parent",len(model.model.layers))
        lm=LatentLM(model,factors)
        ranks=json.loads((BUNDLE/"manifest.json").read_text())["conditions"]["loss_b50_seed0"]["ranks"]
        lm.set_ranks(ranks)
        return lm
    return StaticLatentLM(model,info["ranks"],already_installed=True)


def logits(lm,ids,split=False):
    lm.reset()
    if split:
        result=torch.cat([lm.step(ids[:,:9]),lm.step(ids[:,9:])],1)
    else:result=lm.step(ids)
    lm.reset()
    return result


def compare(actual,reference,ids):
    delta=(actual-reference).float()
    relative=float(delta.norm()/reference.float().norm())
    def nll(x):return float(F.cross_entropy(x[0,:-1].float(),ids[0,1:]))
    result={"max_abs":float(delta.abs().max()),"relative_l2":relative,"nll_error":abs(nll(actual)-nll(reference))}
    result["passed"]=result["max_abs"]<=5e-4 and relative<=1e-5 and result["nll_error"]<=1e-4
    return result


@torch.inference_mode()
def verify():
    setup();ids=windows()[:1,:32]
    native=lm_for("native");reference=logits(native,ids).clone()
    records={"native_cached":compare(logits(native,ids,True),reference,ids)}
    del native;gc.collect()
    full=lm_for("full_rank")
    records["native_vs_static_full_rank"]=compare(logits(full,ids),reference,ids)
    del full,reference;gc.collect()
    flexible=lm_for("flexible");reference=logits(flexible,ids).clone()
    flex_bytes=tensor_payload(flexible.model)
    flexible.close();del flexible;gc.collect()
    static=lm_for("loss_b50_seed0")
    records["flexible_vs_static"]=compare(logits(static,ids),reference,ids)
    records["flexible_vs_static_cached"]=compare(logits(static,ids,True),reference,ids)
    records["static_reset"]=compare(logits(static,ids),logits(static,ids),ids)
    result={"passed":all(r["passed"] for r in records.values()),"controls":records,
        "model_tensor_payload":{"flexible_model_excluding_external_factors":flex_bytes,"static":tensor_payload(static.model)},
        "bundle_manifest_sha256":file_hash(BUNDLE/"manifest.json"),"environment":environment()}
    write_json(OUT/"verification.json",result)
    print(json.dumps(result),flush=True)
    if not result["passed"]:raise AssertionError("Pretrained static gate failed")


def require_gate():
    if not json.loads((OUT/"verification.json").read_text())["passed"]:raise ValueError("Numerical gate required")


def quality_child(condition):
    setup();require_gate()
    directory=OUT/"full-wikitext2"/condition;directory.mkdir(parents=True,exist_ok=True)
    selected=windows()
    old=json.loads(Path("results/research/math-parent-cpu/manifest.json").read_text())["data"]["evaluation"]["window_indices"]
    excluded=sorted({index//8 for index in old})
    spec={"condition":condition,"sequence_length":1024,"chunk_size":1024,"all_windows":len(selected),
          "excluded_overlap_windows":excluded,"bundle_manifest_sha256":file_hash(BUNDLE/"manifest.json"),
          "selection":"all complete test windows; primary excludes pilot-overlapping 1024-token blocks"}
    if (directory/"spec.json").exists() and json.loads((directory/"spec.json").read_text())!=spec:
        raise ValueError("Quality specification changed")
    write_json(directory/"spec.json",spec)
    if (directory/"completion.json").exists():return
    lm=lm_for(condition)
    write_json(directory/"environment.json",environment())
    path=directory/"per_window.json"
    saved=json.loads(path.read_text()) if path.exists() else {}
    start=time.perf_counter()
    for i,sequence in enumerate(selected):
        if str(i) in saved:continue
        t=time.perf_counter()
        lp=token_logprobs(lm,sequence,1024)
        saved[str(i)]={"nll_sum":-float(lp.double().sum()),"n_tokens":lp.numel(),"seconds":time.perf_counter()-t}
        write_json(path,saved)
        if i%5==0:print(f"{condition}: window {i+1}/{len(selected)} ({time.perf_counter()-t:.1f}s)",flush=True)
    def aggregate(indices):
        rows=[saved[str(i)] for i in indices]
        total=sum(r["nll_sum"] for r in rows);n=sum(r["n_tokens"] for r in rows)
        mean=total/n
        return {"mean_nll":mean,"ppl":float(torch.exp(torch.tensor(mean,dtype=torch.float64))),"n_windows":len(rows),"n_tokens":n}
    result={"full_test":aggregate(range(len(selected))),"primary_unseen":aggregate([i for i in range(len(selected)) if i not in excluded]),
        "seconds_this_session":time.perf_counter()-start,"process_memory":process_memory(),
        "model_tensor_payload":tensor_payload(lm.model)}
    write_json(directory/"results.json",result)
    write_json(directory/"completion.json",{"status":"completed_full_wikitext2","full_calibration_protocol":False})
    print(json.dumps(result),flush=True)


def quality():
    require_gate()
    # Check the second allocation too, before inspecting its expanded outcomes.
    gate_path=OUT/"energy_verification.json"
    if not gate_path.exists():
        setup()
        with torch.inference_mode():
            ids=windows()[:1,:32]
            flexible=lm_for("flexible")
            ranks=json.loads((BUNDLE/"manifest.json").read_text())["conditions"]["energy_b50"]["ranks"]
            flexible.set_ranks(ranks)
            reference=logits(flexible,ids).clone()
            flexible.close();del flexible;gc.collect()
            deployed=lm_for("energy_b50")
            checks={"prefill":compare(logits(deployed,ids),reference,ids),
                    "cached":compare(logits(deployed,ids,True),reference,ids)}
            write_json(gate_path,{"passed":all(r["passed"] for r in checks.values()),"controls":checks,
                                 "bundle_manifest_sha256":file_hash(BUNDLE/"manifest.json")})
            del deployed,reference;gc.collect()
    if not json.loads(gate_path.read_text())["passed"]:raise AssertionError("Energy static numerical gate failed")
    for condition in ("native","energy_b50","loss_b50_seed0"):
        if (OUT/"full-wikitext2"/condition/"completion.json").exists():continue
        print("Starting full held-out condition: "+condition,flush=True)
        with (OUT/("quality-"+condition+".log")).open("w",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-u","-m","research.static_followup","quality-child","--condition",condition],stdout=log,stderr=subprocess.STDOUT,check=True)
    print("All full held-out conditions complete",flush=True)


@torch.inference_mode()
def memory_child(condition,length,output):
    setup();require_gate();out=Path(output)
    marker=out.with_suffix(".phase.json")
    def phase(name):
        for attempt in range(10):
            try:
                write_json(marker,{"phase":name,"pid":os.getpid()})
                return
            except PermissionError:
                if attempt==9:raise
                time.sleep(.01)
    phase("loading");ids=windows()[:1,:length];lm=lm_for(condition)
    phase("warmup")
    lm.model(input_ids=ids[:,:32],past_key_values=lm.cache,use_cache=True,logits_to_keep=1)
    lm.reset();gc.collect()
    phase("inference")
    start=time.perf_counter()
    output_logits=lm.model(input_ids=ids,past_key_values=lm.cache,use_cache=True,logits_to_keep=1).logits
    for _ in range(8):
        next_id=output_logits[:,-1].argmax(-1,keepdim=True)
        output_logits=lm.model(input_ids=next_id,past_key_values=lm.cache,use_cache=True,logits_to_keep=1).logits
    result={"condition":condition,"context":length,"decode_steps":8,"cache_bytes":lm.cache_bytes(),
        "model_tensor_payload":tensor_payload(lm.model),"seconds":time.perf_counter()-start,
        "end_memory":process_memory(),"environment":environment()}
    if condition=="flexible":
        result["external_source_factor_bytes"]=sum(t.numel()*t.element_size() for kv in lm.factors.values() for triple in kv.values() for t in triple)
    write_json(out,result);phase("done")


def memory():
    require_gate();directory=OUT/"memory";directory.mkdir(parents=True,exist_ok=True)
    variants=("native","flexible","loss_b50_seed0")
    for length in (128,1024):
        for repetition in range(3):
            order=variants[repetition:]+variants[:repetition]
            for condition in order:
                path=directory/f"{condition}_t{length}_r{repetition}.json"
                if path.exists() and "sampled_phase_peaks" in json.loads(path.read_text()):continue
                marker=path.with_suffix(".phase.json");marker.unlink(missing_ok=True)
                print(f"Memory: {condition}, T={length}, repeat={repetition}",flush=True)
                with path.with_suffix(".log").open("w",encoding="utf-8") as log:
                    proc=subprocess.Popen([sys.executable,"-u","-m","research.static_followup","memory-child","--condition",condition,"--length",str(length),"--output",str(path)],stdout=log,stderr=subprocess.STDOUT)
                    peaks={};samples=0;last_sample=None;max_gap=0.
                    while proc.poll() is None:
                        if marker.exists():
                            try:state=json.loads(marker.read_text())
                            except (OSError,json.JSONDecodeError):
                                time.sleep(.01)
                                continue
                            try:measurement=process_memory(state["pid"])
                            except OSError:measurement=None
                            if measurement:
                                now=time.perf_counter()
                                if last_sample is not None:max_gap=max(max_gap,now-last_sample)
                                last_sample=now;samples+=1
                                phase=peaks.setdefault(state["phase"],{"rss":0,"private_commit":0})
                                for key in phase:phase[key]=max(phase[key],measurement[key])
                        time.sleep(.01)
                    if proc.returncode:raise RuntimeError(f"Memory child failed; inspect {path.with_suffix('.log')}")
                result=json.loads(path.read_text())
                result.update(sampled_phase_peaks=peaks,samples=samples,max_sample_gap_seconds=max_gap,
                    requested_sampling_interval_seconds=.01,repetition=repetition)
                write_json(path,result)
    write_json(directory/"completion.json",{"status":"completed_isolated_cpu_memory_probes","runs":18})


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["verify","quality","quality-child","memory","memory-child"])
    parser.add_argument("--condition");parser.add_argument("--length",type=int);parser.add_argument("--output")
    args=parser.parse_args()
    if args.stage=="verify":verify()
    elif args.stage=="quality":quality()
    elif args.stage=="quality-child":quality_child(args.condition)
    elif args.stage=="memory":memory()
    else:memory_child(args.condition,args.length,args.output)
