"""Artifact-based completion checks; no CUDA hardware needed to audit results."""
import json
import math
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def audit_job(job):
    root=Path(job["output"])
    kind=job["kind"]
    if kind=="audio_manifest":
        if not root.exists(): return False
        spec=read(root)
        cal={i for group in spec["calibration_indices"].values() for i in group}
        assert not cal.intersection(spec["evaluation_indices"]),"Audio indices overlap"
        assert spec["require_disjoint_speakers"] and len(spec["data_revision"])==40
        assert len(spec["speaker_groups"]["evaluation"])>=12
        return True
    if kind=="pilot":
        if not (root/"pilot.json").exists(): return False
        assert read(root/"verification.json")["passed"],"Pilot numerical gate failed"
        assert read(root/"pilot.json")["gpu"],"Pilot GPU identity missing"
        return True
    if not (root/"completion.json").exists(): return False
    cfg=read(job["config"]) if job.get("config") else {}
    completion=read(root/"completion.json")
    if kind=="text":
        assert read(root/"run_spec.json")["config"]==cfg,"Text config mismatch"
        assert read(root/"verification.json")["passed"],"Text numerical gate failed"
        results=read(root/"results.json")
        assert len(results)==18,"Missing text conditions"
        manifest=read(root/"manifest.json")
        n_windows=manifest["data"]["evaluation"]["available_windows"]
        assert manifest["data"]["evaluation"]["window_indices"]==list(range(n_windows))
        assert cfg["device"]=="cuda" and cfg["calibration_sequences"]==128 and cfg["seeds"]==[0,1,2]
        for seed in cfg["seeds"]:
            assert len(manifest["data"][f"calibration_seed{seed}"]["selected_document_ids"])==128
            sensitivity=read(root/f"sensitivity_seed{seed}.json")
            spectra=read(root/"spectra.json")
            assert set(sensitivity["units"])==set(spectra)
            for unit,rows in sensitivity["units"].items():
                expected={str(round(len(spectra[unit])*f)) for f in cfg["rank_fractions"]}
                assert set(rows)==expected,"Missing sensitivity ranks"
        for name,result in results.items():
            assert result["piqa"]["n"]==1838 and result["arc_easy"]["n"]==2376
            assert result["n_tokens"]==n_windows*1023
            assert len(result["per_sequence"])==n_windows
            assert math.isclose(result["ppl"],math.exp(result["mean_nll"]),rel_tol=1e-7)
            assert math.isclose(result["mean_nll"],sum(r["nll_sum"] for r in result["per_sequence"])/result["n_tokens"],rel_tol=1e-7)
            if "allocation" in result:
                assert result["cache_bytes"]==1024*4*sum(result["allocation"]["ranks_by_unit"].values())
        assert results["half_storage"]["cache_bytes"]*2==results["uncompressed"]["cache_bytes"]
        assert completion["full_protocol_complete"] and completion["metrics"]==18
    elif kind=="opt":
        assert read(root/"verification.json")["all_pass"]
        metrics=list((root/"metrics").glob("*.json"))
        assert len(metrics)==17
        for path in metrics:
            result=read(path)
            assert result["piqa"]["n"]==1838 and result["arc_easy"]["n"]==2376
            assert result["memory"]["match"]
        import csv
        layers=read(root/"manifest.json")["config"]["num_hidden_layers"]
        for seed in (0,1,2):
            rows=list(csv.DictReader((root/f"sensitivity_seed{seed}.csv").open()))
            assert len(rows)==layers*2*7 and all(int(r["n_tokens"])==128*1023 for r in rows)
    elif kind=="reasoning":
        assert read(root/"verification.json")["passed"]
        assert completion["n_conditions"]==6
        keys={f"{i}:{draw}" for i in cfg["indices"] for draw in range(len(cfg["sampling_seeds"]))}
        from research.scoring import final_number,last_number
        for name in ["uncompressed","half_storage"]+cfg["allocation_conditions"]:
            rows=read(root/"conditions"/(name+".json"))
            assert set(rows)==keys,"Missing reasoning samples"
            for row in rows.values():
                assert row["gold"] is not None
                assert row["strict_answer"]==final_number(row["text"])
                assert row["flexible_answer"]==last_number(row["text"])
                assert row["strict_correct"]==(row["strict_answer"]==row["gold"])
    elif kind=="memory":
        expected=4*len(cfg["contexts"])*cfg["repeats"]
        assert completion["n_probes"]==expected
        for context in cfg["contexts"]:
            for repeat in range(cfg["repeats"]):
                rows={name:read(root/f"{name}-T{context}-r{repeat}.json") for name in ("native","half_storage","energy_b50","loss_b50_seed0")}
                for row in rows.values():
                    assert row["peak_cuda_allocated"]>=row["baseline_cuda_allocated"]>0
                    assert row["environment"]["cuda"]
                assert all(rows[c]["final_cache_bytes"]*2==rows["native"]["final_cache_bytes"] for c in rows if c!="native")
    elif kind=="activation":
        assert completion["metrics"]==19 and len(read(root/"results.json"))==19
        for seed in (0,1,2): assert read(root/f"verification_seed{seed}.json")["passed"]
    elif kind in {"audio","video"}:
        assert read(root/"verification.json")["passed"]
        results=read(root/"results.json")
        assert len(results)==(17 if kind=="audio" else 7)
        assert read(root/"manifest.json")["spec"]["device"].startswith("cuda")
        if kind=="video":
            controls=read(root/"calibration_control.json")
            assert controls["video_prompt_tokens"]==controls["matched_text_prompt_tokens"]
    else:
        raise ValueError("Unknown job kind: "+kind)
    return True
