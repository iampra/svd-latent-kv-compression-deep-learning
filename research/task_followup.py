"""Resumable full task evaluation of frozen deployments and storage control."""
import argparse
import gc
import json
import shutil
from pathlib import Path
import subprocess
import sys
import time

import torch
from transformers import AutoTokenizer

from adapters.static_latent import load_bundle
from data import load
from evaluation.branched_tasks import score_candidates
from evaluation.half_cache import HalfStorageLM
from evaluation.tasks import continuation_loglik, piqa_request, arc_request
from research.common import environment, file_hash, write_json
from research.export_static import BUNDLE
from research.static_followup import lm_for, setup

OUT = Path("results/research/task-followup")
CONDITIONS = ("native", "energy_b50", "loss_b50_seed0", "half_storage")


def get_lm(condition):
    if condition == "half_storage":
        model, _ = load_bundle(BUNDLE, "native")
        return HalfStorageLM(model)
    return lm_for(condition)


def tokenizer():
    from runner.environment import load_hf_token
    load_hf_token()
    source = json.loads((BUNDLE/"manifest.json").read_text())["provenance"]
    return AutoTokenizer.from_pretrained(source["model_id"], revision=source["revision"])


def tasks():
    return (("piqa", load.piqa_examples, piqa_request),
            ("arc_easy", load.arc_easy_examples, arc_request))


@torch.inference_mode()
def child(condition):
    setup()
    directory = OUT/condition
    directory.mkdir(parents=True, exist_ok=True)
    spec = {"condition":condition, "bundle_manifest_sha256":file_hash(BUNDLE/"manifest.json"),
            "plan_sha256":file_hash("research/CPU_COMPLETION_PLAN.md"),
            "task_manifest_sha256":{name:file_hash(Path("data/manifests")/filename)
                for name,filename in (("piqa","piqa_validation.json"),("arc_easy","arc_easy_test.json"))}}
    if (directory/"spec.json").exists() and json.loads((directory/"spec.json").read_text()) != spec:
        raise ValueError("Frozen task specification changed")
    write_json(directory/"spec.json", spec)
    if (directory/"completion.json").exists():
        return
    tok = tokenizer()
    lm = get_lm(condition)
    controls = []
    # Check optimization before computing aggregate task outcomes.
    for name, loader, request in tasks():
        for ex in loader()[:4]:
            context, answers = request(ex)
            reference = [continuation_loglik(lm,tok,context,a) for a in answers]
            actual = score_candidates(lm,tok,context,answers)
            error = max(abs(a[0]-r[0]) for a,r in zip(actual,reference))
            decisions = []
            for normalize in (False, True):
                def winner(scores):
                    return max(range(len(scores)), key=lambda i:scores[i][0]/(len(answers[i]) if normalize else 1))
                decisions.append(winner(actual) == winner(reference))
            controls.append({"task":name,"id":ex["id"],"max_abs_score_error":error,
                             "same_decisions":all(decisions),
                             "passed":error<=0.002 and all(decisions) and [n for _,n in actual]==[n for _,n in reference]})
    ids = torch.tensor([[1,2,3,4,5,6,7,8]])
    lm.reset(); lm.step(ids)
    cache_bytes = lm.cache_bytes()
    dtypes = sorted({str(t.dtype) for layer in lm.cache.layers for t in (layer.keys,layer.values)})
    lm.reset()
    gate = {"passed":all(r["passed"] for r in controls),"controls":controls,
            "cache_bytes_at_8_tokens":cache_bytes,"cache_dtypes":dtypes,"environment":environment(),
            "scoring_mode":"shared_prefix" if getattr(lm,"allow_prefix_branching",True) else "independent_candidates"}
    prior=directory/"verification.json"
    if prior.exists() and not json.loads(prior.read_text())["passed"]:
        archive=directory/"verification_branched_failed.json"
        if not archive.exists():
            shutil.copyfile(prior,archive)
    write_json(directory/"verification.json", gate)
    if not gate["passed"]:
        raise AssertionError("Pretrained candidate scorer gate failed")
    for name, loader, request in tasks():
        examples = loader()
        path = directory/(name+".json")
        saved = json.loads(path.read_text()) if path.exists() else []
        if [r["id"] for r in saved] != [e["id"] for e in examples[:len(saved)]]:
            raise ValueError("Resume IDs differ from fixed task manifest")
        start = time.perf_counter()
        for ex in examples[len(saved):]:
            t = time.perf_counter()
            context, answers = request(ex)
            scored = score_candidates(lm,tok,context,answers)
            ll = [s for s,_ in scored]
            pred = max(range(len(ll)),key=lambda i:ll[i])
            norm = max(range(len(ll)),key=lambda i:ll[i]/len(answers[i]))
            saved.append({"id":ex["id"],"label":ex["label"],"pred":pred,"pred_norm":norm,
                          "correct":pred==ex["label"],"correct_norm":norm==ex["label"],
                          "loglik":ll,"n_cont_tokens":[n for _,n in scored],"seconds":time.perf_counter()-t})
            if len(saved)%10 == 0 or len(saved)==len(examples):
                write_json(path,saved)
                print(f"{condition} {name}: {len(saved)}/{len(examples)}; session {time.perf_counter()-start:.1f}s",flush=True)
        write_json(directory/(name+"_summary.json"),{
            "n":len(saved),"acc":sum(r["correct"] for r in saved)/len(saved),
            "acc_norm":sum(r["correct_norm"] for r in saved)/len(saved)})
    write_json(directory/"completion.json",{"status":"completed_full_task_sets","full_calibration_protocol":False})
    del lm
    gc.collect()


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    for condition in CONDITIONS:
        if (OUT/condition/"completion.json").exists():
            continue
        with (OUT/(condition+".log")).open("a",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-m","research.task_followup","--child",condition],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    write_json(OUT/"completion.json",{"status":"completed_four_conditions_full_tasks"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--child",choices=CONDITIONS)
    args = parser.parse_args()
    child(args.child) if args.child else run()
