"""Load the fixed manifests as raw text (hash-verified) and as model-specific token sequences."""
import json
from pathlib import Path

import torch

from data import raw
from data.build_manifests import CACHE_DIR, MANIFEST_DIR
from data.sources import C4, SETTINGS


def manifest(name):
    return json.loads((MANIFEST_DIR / f"{name}.json").read_text())


def _c4_texts(docs, split_key):
    cache = CACHE_DIR / "c4_docs.jsonl"
    have = {}
    if cache.exists():
        for line in cache.read_text().splitlines():
            rec = json.loads(line)
            have[rec["id"]] = rec["text"]
    missing = {d["line"] for d in docs if d["id"] not in have}
    if missing:
        for i, rec in raw.iter_c4(split_key, max(missing) + 1):
            if i in missing:
                have[f"{C4[split_key]}#L{i}"] = rec["text"]
        CACHE_DIR.mkdir(exist_ok=True)
        with open(cache, "a") as f:
            for d in docs:
                if d["line"] in missing:
                    f.write(json.dumps({"id": d["id"], "text": have[d["id"]]}) + "\n")
    out = []
    for d in docs:
        text = have[d["id"]]
        if raw.sha256_text(text) != d["sha256"]:
            raise ValueError(f"hash mismatch for {d['id']}")
        out.append(text)
    return out


def calibration_texts(seed):
    return _c4_texts(manifest(f"calibration_seed{seed}")["documents"], "train_file")


def dev_texts():
    return _c4_texts(manifest("dev_c4_validation")["documents"], "validation_file")


def doc_sequences(tokenizer, texts, seq_len=SETTINGS["seq_len"]):
    """First seq_len tokens of each document, shape [n, seq_len]."""
    seqs = []
    for t in texts:
        ids = tokenizer(t).input_ids
        if len(ids) < seq_len:
            raise ValueError(f"document tokenizes to {len(ids)} < {seq_len} tokens")
        seqs.append(ids[:seq_len])
    return torch.tensor(seqs, dtype=torch.long)


def calibration_sequences(tokenizer, seed, seq_len=SETTINGS["seq_len"]):
    return doc_sequences(tokenizer, calibration_texts(seed), seq_len)


def dev_sequences(tokenizer, seq_len=SETTINGS["seq_len"]):
    return doc_sequences(tokenizer, dev_texts(), seq_len)


def wikitext2_windows(tokenizer, seq_len=SETTINGS["seq_len"], max_windows=None):
    text = raw.wikitext2_test_text()
    if raw.sha256_text(text) != manifest("wikitext2_test")["sha256"]:
        raise ValueError("wikitext2 test text hash mismatch")
    ids = tokenizer(text).input_ids
    n = len(ids) // seq_len
    if max_windows is not None:
        n = min(n, max_windows)
    return torch.tensor(ids[:n * seq_len], dtype=torch.long).view(n, seq_len)


def _verified(name, examples, max_examples):
    want = manifest(name)["examples"]
    if len(want) != len(examples):
        raise ValueError(f"{name}: {len(examples)} examples, manifest has {len(want)}")
    for e, w in zip(examples, want):
        if e["id"] != w["id"] or raw.task_example_hash(e) != w["sha256"]:
            raise ValueError(f"{name}: example {e['id']} does not match manifest")
    return examples if max_examples is None else examples[:max_examples]


def piqa_examples(max_examples=None):
    return _verified("piqa_validation", raw.piqa_validation(), max_examples)


def arc_easy_examples(max_examples=None):
    return _verified("arc_easy_test", raw.arc_easy_test(), max_examples)
