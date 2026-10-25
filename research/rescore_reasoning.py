"""Post hoc format-sensitivity audit; never replace prespecified strict scores."""

from pathlib import Path
import json

from research.common import file_hash, write_json
from research.scoring import last_number


def rescore(root=Path("results/research")):
    root = Path(root)
    records = []
    for study in ("reasoning-parent", "reasoning-distill"):
        source = root/study/"results.json"
        if not (root/study/"completion.json").exists():
            continue
        results = json.loads(source.read_text())
        for name, result in results.items():
            for mode in ("generation", "extended_generation"):
                rows = []
                for row in result[mode]:
                    # A final-looking intermediate number at the token limit
                    # is not a completed answer under either scoring rule.
                    extracted = last_number(row["text"]) if not row["truncated"] else None
                    rows.append({"index": row["index"], "cap": row["generation_limit"], "gold": row["gold"],
                        "truncated": row["truncated"], "strict_correct": row["correct"],
                        "flexible_last_number": extracted, "flexible_correct": extracted == row["gold"]})
                if rows:
                    records.append({"study": study, "condition": name, "mode": mode, "n_questions": len(rows),
                        "strict_score": sum(r["strict_correct"] for r in rows)/len(rows),
                        "post_hoc_flexible_score": sum(r["flexible_correct"] for r in rows)/len(rows),
                        "source_results_sha256": file_hash(source), "per_question": rows})
    output = {"status": "post_hoc_format_sensitivity_not_replacement_primary_score", "records": records,
        "rule": "last signed integer/decimal, commas normalized, only if generation stopped before cap",
        "reference": "research/harness_reference.json; strict/flexible reporting precedent only, not identical harness regex/prompts/fewshot/stops",
        "limitations": "last numeric mention can be an intermediate or contradictory number; capped outputs remain censored; no official GSM8K benchmark score"}
    write_json(root/"analysis/format_sensitivity.json", output)
    return output


if __name__ == "__main__":
    print(json.dumps(rescore()))
