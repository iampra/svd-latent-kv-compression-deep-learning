"""Audit full task rows and write a result narrative without imputing missing runs."""
import json
from pathlib import Path

from data import load
from research.common import file_hash, paired_interval, write_json
from research.task_followup import OUT, CONDITIONS


def run():
    summaries={}
    rows_by_condition={}
    paths=[]
    complete=True
    for condition in CONDITIONS:
        directory=OUT/condition
        summaries[condition]={}
        rows_by_condition[condition]={}
        gate=directory/"verification.json"
        if not gate.exists() or not json.loads(gate.read_text())["passed"]:
            complete=False
        else:
            paths.append(gate)
        for name,loader in (("piqa",load.piqa_examples),("arc_easy",load.arc_easy_examples)):
            expected=loader()
            path=directory/(name+".json")
            rows=json.loads(path.read_text()) if path.exists() else []
            if [r["id"] for r in rows] != [r["id"] for r in expected[:len(rows)]] or len(rows)>len(expected):
                raise ValueError("Task rows do not match the pinned manifest")
            for row,example in zip(rows,expected):
                if row["label"] != example["label"] or row["correct"] != (row["pred"]==row["label"]) or row["correct_norm"] != (row["pred_norm"]==row["label"]):
                    raise ValueError("Task labels or recorded correctness disagree")
                if len(row["loglik"]) != len(example["choices"]):
                    raise ValueError("Wrong candidate count")
                raw=max(range(len(row["loglik"])),key=lambda i:row["loglik"][i])
                normalized=max(range(len(row["loglik"])),key=lambda i:row["loglik"][i]/len(" "+example["choices"][i]))
                if raw!=row["pred"] or normalized!=row["pred_norm"]:
                    raise ValueError("Predictions differ from saved scores")
            done=len(rows)==len(expected)
            complete &= done
            summaries[condition][name]={"n":len(rows),"expected":len(expected),"complete":done,
                "acc":sum(r["correct"] for r in rows)/len(rows) if rows else None,
                "acc_norm":sum(r["correct_norm"] for r in rows)/len(rows) if rows else None}
            rows_by_condition[condition][name]=rows
            if path.exists(): paths.append(path)
    contrasts={}
    if complete:
        payload={condition:json.loads((OUT/condition/"verification.json").read_text())["cache_bytes_at_8_tokens"] for condition in CONDITIONS}
        if any(payload[c]*2!=payload["native"] for c in CONDITIONS[1:]):
            raise ValueError("The three 50% conditions do not match measured persistent KV bytes")
        for condition in CONDITIONS[1:]:
            contrasts[condition]={}
            for name in ("piqa","arc_easy"):
                contrasts[condition][name]={}
                for metric in ("correct","correct_norm"):
                    base=[float(r[metric]) for r in rows_by_condition["native"][name]]
                    trial=[float(r[metric]) for r in rows_by_condition[condition][name]]
                    result=paired_interval(base,trial)
                    # Reuse paired descriptive bootstrap; these are binary accuracy differences, not NLL.
                    result["mean_delta_accuracy"]=result.pop("mean_delta_nll")
                    result["interpretation"]="conditional paired example bootstrap; one checkpoint and allocation; not seed robustness"
                    contrasts[condition][name][metric]=result
    write_json(OUT/"summary.json",{"complete_task_sets":complete,"conditions":summaries,"vs_native":contrasts})
    lines=["# Full downstream task follow-up", "", "Working research draft; human verification and independent reproduction remain pending.","",
           "The hypothesis was that measured-loss allocation beats spectral allocation at equal KV bytes. The half-storage control asks whether that advantage survives a simpler precision baseline.","",
           "| Condition | PIQA completed | PIQA acc | ARC-Easy completed | ARC-Easy acc |", "|---|---:|---:|---:|---:|"]
    def percent(value):return "pending" if value is None else f"{value*100:.2f}%"
    for condition in CONDITIONS:
        p=summaries[condition]["piqa"]; a=summaries[condition]["arc_easy"]
        lines.append(f"| {condition} | {p['n']}/{p['expected']} | {percent(p['acc'])} | {a['n']}/{a['expected']} | {percent(a['acc'])} |")
    lines.extend(["", "Only complete aligned task sets support final comparisons. Partial accuracies are progress indicators and may reflect example ordering.","",
        "The SVD allocations were frozen from the earlier one-document Math pilot; the selected loss seed was post hoc. Full task evaluation does not convert its calibration into the 128-document protocol. CPU FP32 storage baselines do not establish GPU gains.","",
        "See summary.json for character-normalized accuracy and conditional paired accuracy differences. Earlier full WikiText results showed a substantial native-quality cost despite a better result than spectral energy. Each downstream result must be interpreted separately."])
    lines.extend(["", "## Full WikiText-2 comparison", "",
                  "| Condition | Unseen-window perplexity |", "|---|---:|"])
    for condition in CONDITIONS:
        path=Path("results/research/static-deployment/full-wikitext2")/condition/"results.json"
        if path.exists():
            result=json.loads(path.read_text())
            lines.append(f"| {condition} | {result['primary_unseen']['ppl']:.5f} |")
            paths.append(path)
        else:
            lines.append(f"| {condition} | pending |")
    lines.extend(["", "## Full calibration studies", "",
                  "These studies test the allocation hypothesis with 128 documents per seed on smaller checkpoints. Their model sizes and precisions differ from the Math deployment study, so compare methods within each study."])
    opt=Path("results/opt/opt125-full-cpu")
    qwen=Path("results/research/qwen05-full-cpu")
    for name,root in (("OPT-125M",opt),("Qwen2.5-0.5B, original eight-rank grid",qwen),
                      ("Qwen2.5-0.5B, revised quarter-step grid",Path("results/research/qwen05-quartergrid-cpu"))):
        done=(root/"completion.json").exists()
        lines.extend(["",f"### {name}","", "Full run complete." if done else "Full run pending or interrupted; no completion claim.",""])
        if root==opt:
            metrics={p.stem:json.loads(p.read_text()) for p in (root/"metrics").glob("*.json")}
            paths.extend((root/"metrics").glob("*.json"))
        else:
            result_path=root/"results.json"
            metrics=json.loads(result_path.read_text()) if result_path.exists() else {}
            if result_path.exists(): paths.append(result_path)
        if metrics:
            lines.extend(["| Condition | Perplexity | PIQA acc | ARC-Easy acc |", "|---|---:|---:|---:|"])
            for condition,result in sorted(metrics.items()):
                lines.append(f"| {condition} | {result['ppl']:.5f} | {percent(result.get('piqa',{}).get('acc'))} | {percent(result.get('arc_easy',{}).get('acc'))} |")
        if (root/"cpu_forecast.json").exists(): paths.append(root/"cpu_forecast.json")
        if done: paths.append(root/"completion.json")
    lines.extend(["", "The mechanism remains a hypothesis: single-unit calibration damage is additive in the optimizer, while attention and residual streams interact when units are compressed together. Earlier measured joint calibration residuals support that limitation. More calibration can reduce sampling noise; it cannot make the additive model exact.","",
        "A successful comparison against energy supports the allocation method only at that model, budget and sample. If half-storage preserves quality better, SVD has not established the best practical CPU tradeoff. If downstream accuracy changes differently from perplexity, the metrics measure different behavior; do not select whichever metric favors the hypothesis.","",
        "GPU scalability, native-MLA integration, large labeled audio/video benchmarks, gated Llama access, independent replication and human verification remain separate dependencies. This automated report does not mark those completed."])
    (OUT/"REPORT.md").write_text("\n".join(lines)+"\n",encoding="utf-8",newline="\n")
    write_json(OUT/"evidence_index.json",{str(path):file_hash(path) for path in sorted(paths)})
    print(json.dumps({"complete":complete,"conditions":summaries}),flush=True)


if __name__=="__main__":run()
