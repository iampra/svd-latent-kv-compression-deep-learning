"""Generate an evidence-bound report, including incomplete/negative outcomes."""
import csv
import json
from pathlib import Path
import statistics
from datetime import datetime,timezone

from research.common import file_hash, paired_interval, write_json

ROOT=Path("results/research/static-deployment")
CONDITIONS=("native","energy_b50","loss_b50_seed0")


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def report():
    root=ROOT
    from research.static_audit import audit
    audit()
    memory=[]
    for path in sorted((root/"memory").glob("*_r[0-2].json")):
        row=read(path)
        if "sampled_phase_peaks" not in row:continue
        phase=row["sampled_phase_peaks"]["inference"]
        memory.append({"condition":row["condition"],"context":row["context"],"repeat":row["repetition"],
            "sampled_inference_peak_rss":phase["rss"],"sampled_inference_peak_commit":phase["private_commit"],
            "lifetime_peak_rss":row["end_memory"]["lifetime_peak_rss"],
            "lifetime_peak_commit":row["end_memory"]["lifetime_peak_commit"],
            "cache_bytes":row["cache_bytes"],"model_registered_tensor_bytes":row["model_tensor_payload"],
            "external_source_factor_bytes":row.get("external_source_factor_bytes",0),
            "max_sampling_gap_seconds":row["max_sample_gap_seconds"],"seconds":row["seconds"]})
    if memory:
        with (root/"memory_runs.csv").open("w",newline="",encoding="utf-8") as stream:
            writer=csv.DictWriter(stream,fieldnames=list(memory[0]));writer.writeheader();writer.writerows(memory)
    groups=[]
    for context in (128,1024):
        for condition in ("native","flexible","loss_b50_seed0"):
            rows=[r for r in memory if r["context"]==context and r["condition"]==condition]
            if not rows:continue
            group={"context":context,"condition":condition,"repeats":len(rows)}
            for metric in ("sampled_inference_peak_rss","sampled_inference_peak_commit","lifetime_peak_rss","lifetime_peak_commit"):
                values=[r[metric] for r in rows]
                group[metric]={"median":statistics.median(values),"min":min(values),"max":max(values)}
            groups.append(group)
    quality={};progress={}
    for condition in CONDITIONS:
        directory=root/"full-wikitext2"/condition
        if (directory/"completion.json").exists():quality[condition]=read(directory/"results.json")
        if (directory/"per_window.json").exists():progress[condition]=len(read(directory/"per_window.json"))
    comparisons={}
    if len(quality)==3:
        energy_dir=root/"full-wikitext2/energy_b50"
        spec=read(energy_dir/"spec.json")
        indices=[i for i in range(spec["all_windows"]) if i not in spec["excluded_overlap_windows"]]
        rows={c:read(root/"full-wikitext2"/c/"per_window.json") for c in CONDITIONS}
        means={c:[rows[c][str(i)]["nll_sum"]/rows[c][str(i)]["n_tokens"] for i in indices] for c in CONDITIONS}
        comparisons["loss_minus_energy_unseen"]=paired_interval(means["energy_b50"],means["loss_b50_seed0"])
        comparisons["loss_minus_native_unseen"]=paired_interval(means["native"],means["loss_b50_seed0"])
    complete=len(memory)==18 and len(quality)==3
    supervisor=read(root/"supervisor.json") if (root/"supervisor.json").exists() else {}
    status="complete" if complete else "failed" if supervisor.get("state")=="failed" else "in_progress"
    generated=datetime.now(timezone.utc).isoformat()
    result={"status":status,"generated_at_utc":generated,"memory_runs":len(memory),"memory_groups":groups,
        "completed_quality_conditions":list(quality),"quality_progress":progress,"quality_results":quality,
        "descriptive_comparisons":comparisons,"human_verified":False,
        "limitations":["one checkpoint and illustrative post-hoc seed", "small original calibration", "one held-out corpus",
            "sampling may miss transient memory peaks", "mmap working set differs from private commit", "not a GPU benchmark", "not the full calibration/task suite"]}
    write_json(root/"summary.json",result)
    evidence=[root/name for name in ("verification.json","energy_verification.json","long_context_verification.json",
        "bundle_manifest.json","dataset_manifest.json","host.json","test_validation.json")]
    evidence += list((root/"memory").glob("*_r[0-2].json"))
    for condition in quality:
        evidence += list((root/"full-wikitext2"/condition).glob("*.json"))
    write_json(root/"evidence_index.json",{"complete":complete,"human_verified":False,
        "files":[{"path":p.as_posix(),"sha256":file_hash(p)} for p in evidence if p.exists()]})
    lines=["# Static deployment follow-up", "", "AI-assisted working draft; human verification and independent reproduction remain pending.", "",
        "The original pilot retained full bases and original K/V weights. This follow-up exports only selected factor tensors, replaces the K/V weights, and directly loads a shared FP32 trunk. Native and deployed models use the same common weights and loading method.", "",
        f"Status: **{result['status']}** (snapshot {generated}). Memory runs: {len(memory)}/18. Completed full-corpus quality conditions: {len(quality)}/3.", "",
        "## Actual Windows process memory", "", "Fresh sequential subprocesses; three technical repeats; prefill plus eight decode steps; last-token logits only. Values below are median [min, max] MiB. These are repeat ranges, not confidence intervals.", "",
        "| Context | Implementation | Sampled inference peak RSS | OS lifetime peak RSS | Sampled peak private commit |",
        "|---:|---|---:|---:|---:|"]
    if (root/"host.json").exists():
        host=read(root/"host.json")
        lines[4:4]=[f"Host: {host['cpu']}; {host['physical_ram_bytes']/2**30:.2f} GiB RAM; six Torch threads; CPU FP32 eager inference. Hardware identity was recorded after the memory runs.",""]
    control=read(root/"long_context_verification.json")
    text="; ".join(f"{name}: maximum target-logprob difference {row['max_abs_target_logprob_error']:.3g}, mean-NLL difference {row['mean_nll_error']:.3g}" for name,row in control['controls'].items())
    lines[4:4]=["Numerical controls pass. At 1024 tokens with cached 512-token chunks, "+text+". These compare each static model against its corresponding flexible compressed model, not against uncompressed quality.",""]
    def display(group,key):
        r=group[key];return f"{r['median']/2**20:.2f} [{r['min']/2**20:.2f}, {r['max']/2**20:.2f}]"
    for group in groups:
        lines.append(f"| {group['context']} | {group['condition']} | {display(group,'sampled_inference_peak_rss')} | {display(group,'lifetime_peak_rss')} | {display(group,'sampled_inference_peak_commit')} |")
    for context in (128,1024):
        native=next((r for r in groups if r['context']==context and r['condition']=='native'),None)
        static=next((r for r in groups if r['context']==context and r['condition']=='loss_b50_seed0'),None)
        if native and static:
            baseline=native['sampled_inference_peak_rss']['median'];trial=static['sampled_inference_peak_rss']['median'];delta=trial-baseline
            lines+=['',f"At {context} tokens the static median sampled inference peak RSS is {'lower' if delta<0 else 'higher'} by {abs(delta)/2**20:.2f} MiB ({abs(delta)/baseline*100:.2f}%) relative to native. This is a modest process-memory effect, not a 50% total-memory reduction."]
    lines += ["", "RSS is physical working-set usage. Private commit is a different Windows accounting measure; file-backed mmap pages and reserved private memory must not be conflated. The OS lifetime peaks include loading/warmup; sampled inference peaks isolate the labeled workload and may miss short transients. Maximum sampling gaps are retained in memory_runs.csv. No working-set trimming or cache flushing was used.",
        "", "Measurement definitions: [Microsoft PROCESS_MEMORY_COUNTERS_EX](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters_ex).",
        "", "Registered model tensor payload omits the flexible adapter's closure-held prepared bases and external source factors. The process-memory comparison includes their effects. Source-factor bytes are separately recorded; do not interpret registered tensors alone as complete flexible residency.",
        "", "## Complete WikiText-2 evaluation", "", "Allocations were frozen from the earlier 128-token pilot. The new test uses every complete 1024-token window. The primary subset excludes all blocks overlapping the earlier inspected pilot windows; full-test results are secondary and partly inspected. Calibration remains one document: this is not a new full-calibration experiment.", "",
        "| Condition | Completed windows | Primary unseen NLL | Primary unseen PPL | Full-test NLL |", "|---|---:|---:|---:|---:|"]
    for condition in CONDITIONS:
        if condition in quality:
            r=quality[condition];p=r['primary_unseen'];f=r['full_test']
            lines.append(f"| {condition} | {f['n_windows']} | {p['mean_nll']:.6f} | {p['ppl']:.4f} | {f['mean_nll']:.6f} |")
        else:lines.append(f"| {condition} | {progress.get(condition,0)} (running/pending) | — | — | — |")
    if comparisons:
        contrast=comparisons['loss_minus_energy_unseen'];delta=contrast['mean_delta_nll']
        lines += ["", f"On the primary expanded subset, loss-aware allocation {'improves' if delta<0 else 'worsens'} NLL relative to energy by {abs(delta):.6f} nats. The conditional descriptive paired-window interval is {contrast['descriptive_bootstrap_95']}. Corpus windows may be dependent; this is not population significance or independent replication.",
                  "",f"Loss-aware minus native NLL is {comparisons['loss_minus_native_unseen']['mean_delta_nll']:+.6f}. A gain over energy does not establish native-quality preservation."]
    else:lines += ["", "Quality conclusions remain pending. Partial progress is not a completed benchmark result."]
    lines += ["", "## Scope and reproduction", "", "See research/STATIC_PLAN.md for the frozen design. Fixed seed 0 was selected after pilot inspection and was the best pilot seed; no seed-robust claim follows. CPU FP32 eager inference, one checkpoint, no GPU extrapolation, no official task-accuracy or full 128-document calibration claim. Per-window outputs, source revisions, bundle hashes, controls and all memory repetitions are retained. Large model files are ignored and regenerated by research.export_static.",
              "", "Run `python -m research.static_report` to refresh this document. Human source/claim review is unresolved; no submission approval is implied."]
    (root/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    if complete:write_json(root/"completion.json",{"status":"completed_static_deployment_followup","full_task_suite":False,"full_calibration_protocol":False})
    print(json.dumps({"status":result['status'],"memory_runs":len(memory),"quality_progress":progress}))
    return result


if __name__=="__main__":report()
