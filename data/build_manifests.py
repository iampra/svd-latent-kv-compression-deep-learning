"""Build the fixed data manifests (O1). Run once; the JSON outputs are committed, raw text is not.

    python -m data.build_manifests [--tokenizers facebook/opt-1.3b facebook/opt-2.7b]
"""
import argparse
import json
import random
from pathlib import Path

from transformers import AutoTokenizer

from data import raw
from data.sources import ARC_EASY, C4, DATA_PROTOCOL_VERSION, PIQA, SETTINGS, WIKITEXT2

MANIFEST_DIR = Path(__file__).parent / "manifests"
CACHE_DIR = Path(__file__).parent / "cache"
DEFAULT_TOKENIZERS = ["facebook/opt-1.3b", "facebook/opt-2.7b"]


def load_tokenizers(names):
    toks, skipped = {}, {}
    for n in names:
        try:
            toks[n] = AutoTokenizer.from_pretrained(n)
        except Exception as e:  # gated repos without a token
            skipped[n] = f"{type(e).__name__}: {str(e)[:200]}"
    return toks, skipped


def eligible_c4(split_key, max_docs, toks, test_ngrams, limit=None):
    seq_len, n = SETTINGS["seq_len"], SETTINGS["overlap_ngram"]
    keep, stats = [], {"scanned": 0, "too_short_chars": 0, "too_short_tokens": 0, "wikitext_overlap": 0}
    for i, rec in raw.iter_c4(split_key, max_docs):
        if limit is not None and len(keep) >= limit:
            break
        stats["scanned"] += 1
        text = rec["text"]
        if len(text) < SETTINGS["min_doc_chars"]:
            stats["too_short_chars"] += 1
            continue
        if any(len(t(text).input_ids) < seq_len for t in toks.values()):
            stats["too_short_tokens"] += 1
            continue
        if raw.word_ngrams(text, n) & test_ngrams:
            stats["wikitext_overlap"] += 1
            continue
        keep.append({"id": f"{C4[split_key]}#L{i}", "line": i, "url": rec["url"],
                     "sha256": raw.sha256_text(text), "n_chars": len(text), "text": text})
    return keep, stats


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizers", nargs="+", default=DEFAULT_TOKENIZERS)
    args = ap.parse_args()

    toks, skipped = load_tokenizers(args.tokenizers)
    if not toks:
        raise SystemExit("no tokenizer could be loaded")
    common = {"data_protocol": DATA_PROTOCOL_VERSION, "tokenizers_checked": sorted(toks),
              "tokenizers_skipped": skipped, "settings": SETTINGS}

    wt = raw.wikitext2_test_text()
    test_ngrams = raw.word_ngrams(wt, SETTINGS["overlap_ngram"])
    write_json(MANIFEST_DIR / "wikitext2_test.json", {
        **common, "source": WIKITEXT2, "sha256": raw.sha256_text(wt), "n_chars": len(wt),
        "preprocessing": "rows joined with '\\n\\n'; tokenized once per model with default special tokens; "
                         "split into non-overlapping seq_len windows; trailing partial window dropped; "
                         "first token of each window is context only",
        "n_windows_by_tokenizer": {n: len(t(wt).input_ids) // SETTINGS["seq_len"] for n, t in toks.items()},
    })

    pool, pool_stats = eligible_c4("train_file", SETTINGS["c4_pool_docs"], toks, test_ngrams)
    if len(pool) < SETTINGS["n_calibration"]:
        raise SystemExit(f"only {len(pool)} eligible calibration docs")
    dev, dev_stats = eligible_c4("validation_file", SETTINGS["c4_pool_docs"], toks, test_ngrams, SETTINGS["n_dev"])
    seq_rule = "tokenize the full document with the model tokenizer (default special tokens) and keep the first seq_len tokens"

    used = {}
    for seed in SETTINGS["calibration_seeds"]:
        picked = sorted(random.Random(seed).sample(range(len(pool)), SETTINGS["n_calibration"]))
        docs = [pool[j] for j in picked]
        used.update({d["id"]: d for d in docs})
        write_json(MANIFEST_DIR / f"calibration_seed{seed}.json", {
            **common, "source": {**C4, "file": C4["train_file"]}, "seed": seed,
            "selection": f"random.Random({seed}).sample over the eligible pool (ordered by line), sorted",
            "pool_size": len(pool), "pool_stats": pool_stats, "sequence_construction": seq_rule,
            "documents": [{k: d[k] for k in ("id", "line", "url", "sha256", "n_chars")} for d in docs],
        })
    used.update({d["id"]: d for d in dev})
    write_json(MANIFEST_DIR / "dev_c4_validation.json", {
        **common, "source": {**C4, "file": C4["validation_file"]},
        "selection": "first n_dev eligible documents of the validation shard", "pool_stats": dev_stats,
        "sequence_construction": seq_rule,
        "documents": [{k: d[k] for k in ("id", "line", "url", "sha256", "n_chars")} for d in dev],
    })

    for name, src, examples in [("piqa_validation", PIQA, raw.piqa_validation()),
                                ("arc_easy_test", ARC_EASY, raw.arc_easy_test())]:
        write_json(MANIFEST_DIR / f"{name}.json", {
            **common, "source": src, "n_examples": len(examples),
            "examples": [{"id": e["id"], "sha256": raw.task_example_hash(e)} for e in examples],
        })

    CACHE_DIR.mkdir(exist_ok=True)
    with open(CACHE_DIR / "c4_docs.jsonl", "w") as f:
        for d in used.values():
            f.write(json.dumps({"id": d["id"], "text": d["text"]}) + "\n")
    print(f"pool={len(pool)} {pool_stats}\ndev={len(dev)} {dev_stats}\ntokenizers={sorted(toks)} skipped={list(skipped)}")


if __name__ == "__main__":
    main()
