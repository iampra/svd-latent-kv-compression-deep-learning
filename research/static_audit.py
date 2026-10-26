"""Arithmetic and protocol checks for the static deployment follow-up."""
import json
import math
from pathlib import Path

from research.common import file_hash,write_json

ROOT=Path("results/research/static-deployment")


def read(path):return json.loads(Path(path).read_text(encoding="utf-8"))


def audit(require_complete=False):
    bundle=read(ROOT/"bundle_manifest.json")
    cfg=bundle["model_config"]
    dataset=read(ROOT/"dataset_manifest.json") if (ROOT/"dataset_manifest.json").exists() else None
    full_sum=2*cfg["num_hidden_layers"]*cfg["num_key_value_heads"]*(cfg["hidden_size"]//cfg["num_attention_heads"])
    selected_sum=sum(bundle["conditions"]["loss_b50_seed0"]["ranks"].values())
    assert full_sum==2*selected_sum
    seen=set()
    for path in (ROOT/"memory").glob("*_r[0-2].json"):
        row=read(path)
        if "sampled_phase_peaks" not in row:continue
        key=(row["condition"],row["context"],row["repetition"])
        assert key not in seen;seen.add(key)
        expected_sum=full_sum if row["condition"]=="native" else selected_sum
        assert row["cache_bytes"]==(row["context"]+8)*4*expected_sum
        assert row["samples"]>0 and row["max_sample_gap_seconds"]>0
        assert all(row["sampled_phase_peaks"]["inference"][k]>0 for k in ("rss","private_commit"))
    conditions=[]
    for name in ("native","energy_b50","loss_b50_seed0"):
        directory=ROOT/"full-wikitext2"/name
        if not (directory/"completion.json").exists():continue
        spec=read(directory/"spec.json");rows=read(directory/"per_window.json");results=read(directory/"results.json")
        if dataset:
            assert spec["all_windows"]==dataset["all_windows"]
            assert spec["excluded_overlap_windows"]==dataset["excluded_overlapping_windows"]
        assert len(rows)==spec["all_windows"] and set(rows)=={str(i) for i in range(spec["all_windows"])}
        assert all(r["n_tokens"]==1023 and math.isfinite(r["nll_sum"]) for r in rows.values())
        prior=read("results/research/math-parent-cpu/manifest.json")["data"]["evaluation"]["window_indices"]
        assert spec["excluded_overlap_windows"]==sorted({i//8 for i in prior})
        for subset in ("full_test","primary_unseen"):
            selected=[r for i,r in rows.items() if subset=="full_test" or int(i) not in spec["excluded_overlap_windows"]]
            total=sum(r["nll_sum"] for r in selected);tokens=sum(r["n_tokens"] for r in selected)
            assert math.isclose(total/tokens,results[subset]["mean_nll"],abs_tol=1e-12)
            assert results[subset]["n_windows"]==len(selected) and results[subset]["n_tokens"]==tokens
        conditions.append(name)
    assert read(ROOT/"verification.json")["passed"]
    assert read(ROOT/"long_context_verification.json")["passed"]
    if conditions:assert read(ROOT/"energy_verification.json")["passed"]
    complete=len(seen)==18 and len(conditions)==3
    if require_complete:assert complete,"Follow-up is not complete"
    result={"passed":True,"complete":complete,"memory_runs_checked":len(seen),"quality_conditions_checked":conditions,
        "human_verification":False,"scope":"saved arithmetic, declared sample exclusions and numerical-control status"}
    write_json(ROOT/"audit.json",result)
    return result


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument("--require-complete",action="store_true")
    print(json.dumps(audit(parser.parse_args().require_complete)))
