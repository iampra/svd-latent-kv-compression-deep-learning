"""Independent arithmetic/provenance audit of completed research artifacts."""

import json
import math
from pathlib import Path

from research.analyze import ROOT, STUDIES, read
from research.common import file_hash, write_json


def close(actual, expected, message, tolerance=1e-7):
    if not math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance):
        raise AssertionError(f"{message}: {actual} != {expected}")


def validate(require_complete=False):
    checks = []
    for study in STUDIES:
        directory = ROOT/study
        if not (directory/"completion.json").exists():
            if require_complete:
                raise AssertionError(f"Unfinished study: {study}")
            continue
        results = read(directory/"results.json")
        expected_conditions = 7 if study.endswith("ablation") else 6 if study in {"video-smolvlm2", "reasoning-parent", "reasoning-distill"} else 17
        assert len(results) == expected_conditions, (study, len(results))
        if not study.startswith("reasoning"):
            assert read(directory/"verification.json")["passed"], study
            for name, result in results.items():
                if "per_sequence" in result:
                    close(sum(r["nll_sum"] for r in result["per_sequence"])/result["n_tokens"], result["mean_nll"], study+name)
                if "per_example" in result:
                    close(sum(r["nll_sum"] for r in result["per_example"])/result["n_tokens"], result["mean_nll"], study+name)
                    close(sum(r["word_edits"] for r in result["per_example"])/sum(r["reference_words"] for r in result["per_example"]), result["wer"], study+name)
                if "per_clip" in result:
                    close(sum(r["nll"] for r in result["per_clip"])/len(result["per_clip"]), result["mean_nll"], study+name)
                    close(sum(r["teacher_kl"] for r in result["per_clip"])/len(result["per_clip"]), result["mean_teacher_kl"], study+name)
            if "uniform_b25" in results:
                reference = results["uniform_b25"]["mean_nll"]
                for name in ("energy_b25", "loss_b25_seed0", "loss_b25_seed1", "loss_b25_seed2"):
                    close(results[name]["mean_nll"], reference, "Forced minimum-grid equality "+study)
            for budget in (25, 50, 75):
                name = f"energy_b{budget}"
                if name not in results:
                    continue
                for seed in range(3):
                    a, b = results[name], results[f"loss_b{budget}_seed{seed}"]
                    if "cache_bytes" in a:
                        assert a["cache_bytes"] == b["cache_bytes"], study
                    if "per_example" in a:
                        assert [r["id"] for r in a["per_example"]] == [r["id"] for r in b["per_example"]]
                        assert [r["self_attention_bytes"] for r in a["per_example"]] == [r["self_attention_bytes"] for r in b["per_example"]]
        else:
            for result in results.values():
                if result["generation"]:
                    close(sum(r["correct"] for r in result["generation"])/4, result["exact_match_under_cap"], study)
                    assert all(not r["correct"] for r in result["generation"] if r["truncated"])
            assert len(read(directory/"surrogate_diagnostic.json")) == 9, study
        if (directory/"factor_provenance.json").exists():
            config = read(directory/"run_spec.json")["config"]
            provenance = read(directory/"factor_provenance.json")
            for name, expected in provenance["file_hashes"].items():
                assert file_hash(Path(config["factor_directory"])/name) == expected, (study, name)
        checks.append({"study": study, "conditions": len(results), "arithmetic_and_controls_passed": True})
    inventory = read(ROOT/"analysis/evidence_inventory.json")
    for entry in inventory["files"]:
        assert file_hash(entry["path"]) == entry["sha256"], entry["path"]
    report = {"passed": True, "require_complete": require_complete, "studies_checked": checks,
              "evidence_hashes_checked": len(inventory["files"]), "human_scientific_verification": False}
    write_json(ROOT/"analysis/artifact_validation.json", report)
    print(json.dumps(report))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-complete", action="store_true")
    validate(parser.parse_args().require_complete)
