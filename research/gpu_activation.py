"""Activation-second-moment weighted SVD comparator; not an ASVD/Palu reproduction."""
import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from adapters.latent_lm import LatentLM
from allocation import allocate,energy_options,uniform_ranks
from compression.svd import factor_hash
from data import load
from evaluation import tasks
from research.common import environment,file_hash,write_json
from research.cuda_runtime import require_cuda
from research.run_text import record_nll
from research.verification import verify_latent_path
from runner.llama import candidates_for,load_factors


def whitened_factor(weight,second_moment,ridge_fraction):
    """W L = U S Vh and right = Vh L^-1, with C_regularized=L L^T."""
    covariance=second_moment.double().cpu()
    d=covariance.shape[0]
    ridge=ridge_fraction*float(covariance.trace()/d)
    if ridge<=0:
        raise ValueError("Activation covariance has no positive scale")
    chol=torch.linalg.cholesky(covariance+torch.eye(d,dtype=torch.float64)*ridge)
    u,s,vh=torch.linalg.svd(weight.detach().double().cpu()@chol,full_matrices=False)
    right=torch.linalg.solve_triangular(chol.T,vh.T,upper=True).T
    return (u.float(),s.float(),right.float()),ridge


@torch.inference_mode()
def collect_moments(model,sequences):
    sums={}
    counts={}
    handles=[]
    def capture(i,inputs):
        x=inputs[0].reshape(-1,inputs[0].shape[-1]).double()
        product=x.T@x
        sums[i]=product if i not in sums else sums[i]+product
        counts[i]=counts.get(i,0)+x.shape[0]
    for i,layer in enumerate(model.model.layers):
        handles.append(layer.self_attn.k_proj.register_forward_pre_hook(lambda module,inputs,i=i:capture(i,inputs)))
    try:
        for sequence in sequences:
            model.model(input_ids=sequence[None].to(next(model.parameters()).device),use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    return {i:(sums[i]/counts[i]).cpu() for i in sums}


def run(config_file):
    device=require_cuda()
    cfg=json.loads(Path(config_file).read_text())
    source_cfg=json.loads(Path(cfg["source_config"]).read_text())
    source=Path(source_cfg["output"])
    if not (source/"completion.json").exists():
        raise ValueError("Complete ordinary GPU SVD source study first")
    if json.loads((source/"run_spec.json").read_text())["config"]!=source_cfg:
        raise ValueError("Source configuration changed")
    out=Path(cfg["output"])
    spec={"config":cfg,"source_results_sha256":file_hash(source/"results.json"),
          "method":"uncentered second moment; Cholesky ridge; SVD(W L); right=Vh L^-1; no compensation",
          "not_a_reproduction_of":"ASVD, Palu or SVD-LLM"}
    if (out/"spec.json").exists() and json.loads((out/"spec.json").read_text())!=spec:
        raise ValueError("Activation experiment configuration changed")
    write_json(out/"spec.json",spec)
    tok=AutoTokenizer.from_pretrained(source_cfg["model_id"],revision=source_cfg["revision"])
    tok.model_max_length=10**12
    model=AutoModelForCausalLM.from_pretrained(source_cfg["model_id"],revision=source_cfg["revision"],
        dtype=torch.float32,attn_implementation="eager").to(device).eval()
    windows=load.wikitext2_windows(tok,1024)
    results={"uncompressed":json.loads((source/"results.json").read_text())["uncompressed"]}
    write_json(out/"native_reference_reuse.json",{"source":str(source/"results.json"),"sha256":file_hash(source/"results.json"),"new_native_measurement":False})
    for seed in source_cfg["seeds"]:
        sequences=load.calibration_sequences(tok,seed,1024)
        folder=Path(cfg["factor_directory"])/f"seed{seed}"
        if (folder/"manifest.json").exists():
            factors,paths=load_factors(folder,len(model.model.layers))
            meta=json.loads((folder/"manifest.json").read_text())
            digest,hashes=factor_hash(paths)
            if meta["config_sha256"]!=file_hash(config_file) or digest!=meta["factor_hash"] or hashes!=meta["file_hashes"]:
                raise ValueError("Activation factor provenance changed")
        else:
            moments=collect_moments(model,sequences)
            factors={}
            paths=[]
            ridges={}
            folder.mkdir(parents=True,exist_ok=True)
            for i,layer in enumerate(model.model.layers):
                factors[i]={}
                for unit in ("k","v"):
                    triple,ridge=whitened_factor(getattr(layer.self_attn,unit+"_proj").weight,moments[i],cfg["ridge_fraction"])
                    factors[i][unit]=triple
                    ridges[f"L{i:02d}_{unit}"]=ridge
                    path=folder/f"L{i:02d}_{unit}.pt"
                    torch.save(dict(zip(("U","S","Vh"),triple)),path)
                    paths.append(path)
            digest,hashes=factor_hash(paths)
            write_json(folder/"manifest.json",{"config_sha256":file_hash(config_file),"factor_hash":digest,
                "file_hashes":hashes,"ridges":ridges,"seed":seed,"calibration_documents":len(sequences)})
            del moments
        write_json(out/f"factor_provenance_seed{seed}.json",json.loads((folder/"manifest.json").read_text()))
        gate=verify_latent_path(model,factors,windows[:1,:32].to(device))
        write_json(out/f"verification_seed{seed}.json",gate)
        if not gate["passed"]:
            raise ValueError("Whitened full-rank CUDA gate failed; retain diagnostic")
        candidates=candidates_for(factors,source_cfg["rank_fractions"])
        spectra={f"L{i:02d}_{u}":t[1].tolist() for i,kv in factors.items() for u,t in kv.items()}
        energy=energy_options(spectra,candidates,4)
        lm=LatentLM(model,factors)
        try:
            for fraction in source_cfg["budgets"]:
                uniform=uniform_ranks(candidates,fraction)
                target=sum(uniform.values())*4
                for method,ranks in (("uniform",uniform),("weighted_energy",allocate(energy,target,exact=True).ranks)):
                    name=f"{method}_b{round(fraction*100)}_seed{seed}"
                    path=out/"metrics"/(name+".json")
                    if path.exists():
                        results[name]=json.loads(path.read_text())
                        continue
                    lm.set_ranks(ranks)
                    result=record_nll(lm,windows,1024)
                    if result["cache_bytes"]!=target*1024:
                        raise ValueError("Activation comparator missed exact payload budget")
                    result.update(condition=name,allocation={"ranks_by_unit":ranks,"bytes_per_token":target},
                        piqa=tasks.piqa(lm,tok,load.piqa_examples(),1024),
                        arc_easy=tasks.arc_easy(lm,tok,load.arc_easy_examples(),1024))
                    write_json(path,result)
                    results[name]=result
        finally:
            lm.close()
    write_json(out/"manifest.json",{"spec":spec,"environment":environment()})
    write_json(out/"results.json",results)
    write_json(out/"completion.json",{"status":"completed_gpu_activation_comparator","metrics":len(results),"independent_external_method_reproduction":False})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--config",required=True)
    run(p.parse_args().config)
