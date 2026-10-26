"""Plot completed static quality and memory outcomes from retained evidence."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research.common import file_hash, write_json


def run():
    root=Path("results/research/static-deployment")
    out=Path("results/research/analysis")
    summary_path=root/"summary.json"
    summary=json.loads(summary_path.read_text())
    sources=[summary_path]
    labels=["Native", "Energy, 50% KV", "Loss, 50% KV\n(seed 0)"]
    conditions=["native","energy_b50","loss_b50_seed0"]
    quality=[]
    for condition in conditions:
        source=root/"full-wikitext2"/condition/"results.json"
        result=json.loads(source.read_text())["primary_unseen"]
        quality.append(result)
        sources.append(source)
    groups={g["condition"]:g for g in summary["memory_groups"] if g["context"]==1024}
    memory=[groups[c]["sampled_inference_peak_rss"]["median"]/2**20 for c in ("native","loss_b50_seed0")]
    saving=memory[0]-memory[1]
    colors=["#525252","#0072B2","#D55E00"]
    fig,axes=plt.subplots(1,2,figsize=(12,5.4))
    ax=axes[0]
    values=[q["ppl"] for q in quality]
    ax.bar(labels,values,color=colors,width=.65)
    ax.set_yscale("log")
    ax.set_ylim(10,60000)
    for i,value in enumerate(values):
        ax.text(i,value*1.18,f"{value:,.2f}",ha="center",fontsize=11)
    ax.set_ylabel("WikiText-2 perplexity (log scale; lower is better)")
    ax.set_title("Quality: 280 previously uninspected windows")
    ax=axes[1]
    ax.bar(["Native","Static loss, 50% KV"],memory,color=[colors[0],colors[2]],width=.6)
    for i,value in enumerate(memory):
        ax.text(i,value+75,f"{value:,.2f} MiB",ha="center",fontsize=11)
    ax.set_ylim(0,8000)
    ax.set_ylabel("Sampled inference peak RSS (MiB; lower is better)")
    ax.set_title("Memory: 1024-token prefill + 8 decode steps")
    ax.text(.5,.72,f"Saving: {saving:.2f} MiB ({saving/memory[0]*100:.2f}%)\nThree isolated repeats; medians",
            transform=ax.transAxes,ha="center",fontsize=11,
            bbox={"facecolor":"white","edgecolor":"none","alpha":.9,"pad":5})
    for ax in axes:
        ax.spines[["top","right"]].set_visible(False)
        ax.grid(axis="y",alpha=.18)
        ax.set_axisbelow(True)
    fig.suptitle("Qwen2.5-Math-1.5B: allocation improves, deployment tradeoff remains poor",fontsize=14)
    fig.text(.5,.025,"CPU FP32. Frozen one-document allocation; seed 0 selected post hoc. Quality and memory use separate workloads.\n50% refers to targeted KV payload, not total RAM. No GPU extrapolation.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.11,1,.94))
    for extension in ("png","svg"):
        fig.savefig(out/("static_quality_memory."+extension),dpi=180)
    plt.close(fig)
    with (out/"static_quality_memory.csv").open("w",encoding="utf-8",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=["condition","primary_unseen_ppl","primary_unseen_nll","median_peak_rss_mib_1024"])
        writer.writeheader()
        for c,q in zip(conditions,quality):
            writer.writerow({"condition":c,"primary_unseen_ppl":q["ppl"],"primary_unseen_nll":q["mean_nll"],
                "median_peak_rss_mib_1024":groups[c]["sampled_inference_peak_rss"]["median"]/2**20 if c in groups else "not measured"})
    write_json(out/"static_quality_memory_sources.json",{str(p):file_hash(p) for p in sources})


if __name__=="__main__":run()
