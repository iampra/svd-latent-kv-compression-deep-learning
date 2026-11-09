"""Build an evidence-bounded whole-project report, including missing work."""
import argparse
import csv
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics

from research.common import file_hash,write_json
from research.gpu_audit import audit_job


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def table(results):
    candidates=[("mean_nll","NLL"),("ppl","Perplexity"),("piqa","PIQA accuracy"),
                ("arc_easy","ARC-Easy accuracy"),("wer","WER"),("mean_teacher_kl","Teacher KL"),
                ("strict_accuracy_under_cap","Strict accuracy under cap"),("flexible_accuracy_under_cap","Flexible accuracy under cap")]
    columns=[(key,label) for key,label in candidates if any(isinstance(v,dict) and key in v for v in results.values())]
    if not columns:return []
    lines=["| Condition | "+" | ".join(label for _,label in columns)+" |",
           "|---|"+"---:|"*len(columns)]
    for name,result in results.items():
        if not isinstance(result,dict):continue
        values=[]
        for key,_ in columns:
            value=result.get(key)
            if isinstance(value,dict):value=value.get("acc")
            if value is None:values.append("pending")
            elif key in {"piqa","arc_easy","wer","strict_accuracy_under_cap","flexible_accuracy_under_cap"}:values.append(f"{value*100:.2f}%")
            else:values.append(f"{value:.5f}")
        lines.append("| "+name+" | "+" | ".join(values)+" |")
    return lines


def run(suite_path="configs/research/gpu/suite.json",output="results/research/project-report"):
    suite=read(suite_path)
    out=Path(output)
    out.mkdir(parents=True,exist_ok=True)
    sources={}
    def record(path):
        path=Path(path)
        if path.is_file():sources[path.as_posix()]=file_hash(path)
    record(suite_path)
    records=[]
    lines=["# KV compression: evidence, hypotheses and remaining work","",
        "AI-assisted working research report. Human source verification, independent reproduction and submission approval remain pending.","",
        "## Starting hypothesis","",
        "At equal persistent KV bytes, measured calibration-loss damage may choose better per-layer K/V ranks than uniform allocation or weight singular-value energy. We separately ask whether native model quality is preserved and whether actual process/device memory and latency improve. Ordinary SVD rank allocation and activation-weighted bases are different interventions.","",
        "## Reading the evidence","",
        "Lower NLL/perplexity, WER and teacher KL are better; higher task accuracy is better. Perplexity is not accuracy. Compare methods within the same checkpoint, tokenizer, context, precision, dataset and runtime. Three-seed ranges are not confidence intervals. Corpus windows and repeated reasoning samples are dependent; use paired question/window analyses conditionally, not pooled population significance. Teacher KL is preservation of a model, not human-ground-truth accuracy.","",
        "## Existing completed and partial research","",
        "Historical imported OPT-1.3B GPU results and local CPU studies have separate provenance. Their results are not an independently repeated GPU experiment. The CPU FP16-storage control halves FP32 persistent KV storage; it offers no additional halving over a native FP16 cache.",""]
    legacy=["math-parent-cpu","deepseek-distill-cpu-gate2","audio-whisper-tiny","video-smolvlm2",
            "reasoning-parent","reasoning-distill","math-parent-budget75-ablation"]
    for name in legacy:
        root=Path("results/research")/name
        result_path=root/"results.json"
        complete=(root/"completion.json").exists()
        records.append({"id":name,"origin":"local_cpu","complete":complete})
        lines.extend([f"### {name}","","Completed bounded study." if complete else "Incomplete; inspect its original specification.",""])
        for file in ("results.json","completion.json","manifest.json","verification.json"):
            record(root/file)
        if result_path.exists():lines.extend(table(read(result_path))+[""])
    opt_root=Path("results/opt/opt125-full-cpu")
    imported=Path("results/research/analysis/imported_opt_metrics.csv")
    for title,root in (("Imported OPT-1.3B GPU study",Path("results/opt/opt-1p3b")),("Completed local OPT-125M CPU study",opt_root)):
        lines.extend(["### "+title,"", "Source: "+root.as_posix()+". Imported and local execution must remain distinguishable.",""])
        results={p.stem:read(p) for p in (root/"metrics").glob("*.json")}
        for path in (root/"metrics").glob("*.json"):record(path)
        record(root/"completion.json");record(root/"verification.json");record(root/"manifest.json")
        if not results and imported.exists() and root.name=="opt-1p3b":
            record(imported)
            with imported.open() as stream:
                for row in csv.DictReader(stream):
                    results[row["condition"]]={"ppl":float(row["ppl"]),"mean_nll":float(row["mean_nll"]),
                        "piqa":{"acc":float(row["piqa_acc"])},"arc_easy":{"acc":float(row["arc_easy_acc"])}}
        lines.extend(table(results)+[""])
    lines.extend(["### Static deployment and half-storage follow-up","",
        "Qwen2.5-Math-1.5B used frozen one-document pilot allocations; seed0 was selected post hoc. Full WT2 evaluation is not full calibration. CPU memory probes and GPU allocator peaks are distinct workloads/accounting measures.","",
        "| Condition | Primary unseen WT2 perplexity | PIQA accuracy | ARC-Easy accuracy |","|---|---:|---:|---:|"])
    for condition in ("native","energy_b50","loss_b50_seed0","half_storage"):
        quality=Path("results/research/static-deployment/full-wikitext2")/condition/"results.json"
        task_root=Path("results/research/task-followup")/condition
        ppl=f"{read(quality)['primary_unseen']['ppl']:.5f}" if quality.exists() else "pending"
        accuracy=[]
        for task in ("piqa","arc_easy"):
            path=task_root/(task+"_summary.json")
            accuracy.append(f"{read(path)['acc']*100:.2f}%" if path.exists() else "pending")
            record(path)
        record(quality)
        lines.append(f"| {condition} | {ppl} | {accuracy[0]} | {accuracy[1]} |")
    lines.extend(["", "The retained static CPU report measured a modest sub-1% process-memory saving with substantial SVD quality loss; the half-storage comparison preserved measured quality much more closely. Consult the original report for exact workloads and limitations.","",
        "Existing pilot/CPU figures (these are not new GPU measurements):", "",
        "![Allocation quality in the original pilot protocols](../analysis/allocation_quality.png)", "",
        "![Bounded speech/video diagnostics](../analysis/multimodal_outcomes.png)", "",
        "![Completed Math CPU quality versus process memory](../analysis/static_quality_memory.png)", "",
        "## Pending GPU suite: execution ledger","","No GPU job is completed merely because it has a launcher or because its CPU counterpart completed.","",
        "| Job | Group | Status |","|---|---|---|"])
    for job in suite["jobs"]:
        try:status="complete_audited" if audit_job(job) else "pending_or_partial"
        except Exception as exc:status="invalid_or_failed: "+type(exc).__name__+": "+str(exc)
        records.append({"id":job["id"],"origin":"gpu","status":status,"output":job["output"]})
        lines.append(f"| {job['id']} | {job['group']} | {status.replace('|','/')} |")
    for job in suite["jobs"]:
        root=Path(job["output"])
        record(job["config"]) if job.get("config") else None
        if not root.is_dir():
            if root.exists():record(root)
            continue
        for path in root.rglob("*.json"):record(path)
        result_path=root/"results.json"
        if result_path.exists():
            lines.extend(["", "### GPU: "+job["id"],"", "Source: "+result_path.as_posix()+". Consult the execution ledger before interpreting these outputs as complete.",""])
            lines.extend(table(read(result_path)))
        if job["kind"]=="memory":
            rows=[read(p) for p in root.glob("*-T*-r*.json")]
            if rows:
                lines.extend(["", "### GPU memory: "+job["id"],"", "Medians and repeat ranges; allocator peaks exclude model loading, include retained runtime tensors, and are not whole-device nvidia-smi measurements.","",
                    "| Context | Condition | Repeats | Peak allocated MiB, median [min,max] | Median seconds |","|---:|---|---:|---:|---:|"])
                for context,condition in sorted({(r["context"],r["condition"]) for r in rows}):
                    group=[r for r in rows if r["context"]==context and r["condition"]==condition]
                    values=[r["peak_cuda_allocated"]/2**20 for r in group]
                    seconds=statistics.median(r["seconds"] for r in group)
                    lines.append(f"| {context} | {condition} | {len(group)} | {statistics.median(values):.2f} [{min(values):.2f},{max(values):.2f}] | {seconds:.3f} |")
    lines.extend(["", "## Interpreting the hypotheses","",
        "The completed CPU evidence supports a conditional 50%-budget allocation benefit over energy on the tested text models, with reversals at other budgets. OPT-125M's full 128-document calibration still loses to energy in perplexity at 25%, so more calibration alone did not make the method universally superior. Likelihood improvements did not consistently imply speech recognition or reasoning preservation.","",
        "The single-unit additive surrogate had the wrong sign for observed joint calibration damage in the earlier text diagnostics. Nonlinear interactions and calibration noise remain plausible explanations, not experimentally isolated causes. Interpret the activation-second-moment comparator as an in-house basis ablation, not an ASVD/Palu reproduction.","",
        "For each new GPU checkpoint, compare every seed/budget against energy, uniform, native and FP16 storage; report reversals and native-quality costs. Compare static peak allocator memory and latency separately. A correct knapsack solution does not validate its additive model or establish practical optimality.","",
        "## Remaining agent and human tasks","","| Task | Status / dependency |","|---|---|"])
    for task in suite["agent_tasks"]:
        lines.append(f"| {task['id']} | {task['status']}: {task['reason']} |")
    lines.extend(["", "GPU execution does not grant gated Llama access or implement native MLA. The video fixture is not labeled video-QA; repeated text matches length while changing semantics. The speech follow-up is a speaker-disjoint selected subset, not an official full LibriSpeech result. Missing evidence must remain missing.","",
        "## Reproduction and final synthesis","",
        "Follow GPU_AGENT_HANDOFF.md. Keep input revisions, source/config hashes, numerical failures, all outcomes, dataset manifests, CUDA environment and actual cache bytes. Before a VM is deleted, archive results and factors and verify the copied archive locally. No claim of independent peer review or submission readiness is implied.","",
        "The reporting agent must finish the narrative from these audited artifacts: hypothesis, methods, observations, conditional verdict, competing explanations, limitations and the next discriminating experiment. Check primary sources in research/RELATED_WORK.md and record accountable human review before submission.","",
        "Generated at UTC: "+datetime.now(timezone.utc).isoformat()+"."])
    for path in ("research/RESEARCH_STORY.md","research/RESULTS_SNAPSHOT.md","research/RELATED_WORK.md","research/AMENDMENTS.md","GPU_AGENT_HANDOFF.md"):
        record(path)
    (out/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    write_json(out/"evidence_index.json",sources)
    write_json(out/"status.json",{"generated_at_utc":datetime.now(timezone.utc).isoformat(),"studies":records,
        "agent_tasks":suite["agent_tasks"],"human_verified":False,"independently_reproduced":False})
    print(str(out/"REPORT.md"),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--suite",default="configs/research/gpu/suite.json")
    p.add_argument("--output",default="results/research/project-report")
    args=p.parse_args()
    run(args.suite,args.output)
