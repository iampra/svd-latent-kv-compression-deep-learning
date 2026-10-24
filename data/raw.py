"""Readers for the pinned raw sources. Tokenizer-free: every family gets the same text."""
import gzip
import hashlib
import io
import json
import re

import pandas as pd
from huggingface_hub import HfFileSystem, hf_hub_download

from data.sources import ARC_EASY, C4, PIQA, SETTINGS, WIKITEXT2


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _parquet(src, key):
    return pd.read_parquet(hf_hub_download(src["repo"], src[key], repo_type="dataset", revision=src["revision"]))


def iter_c4(split_key, max_docs):
    """Yield (line_index, record) from the head of a pinned C4 shard without downloading all of it."""
    fs = HfFileSystem()
    path = f"datasets/{C4['repo']}@{C4['revision']}/{C4[split_key]}"
    with fs.open(path, "rb", block_size=1 << 22) as fh, gzip.open(fh, "rt", encoding="utf-8") as gz:
        for i, line in enumerate(gz):
            if i >= max_docs:
                break
            yield i, json.loads(line)


def wikitext2_test_text():
    rows = _parquet(WIKITEXT2, "test_file")["text"].tolist()
    return SETTINGS["wikitext_join"].join(rows)


def piqa_validation():
    df = _parquet(PIQA, "validation_file")
    return [
        {"id": f"piqa-val-{i}", "goal": r.goal, "choices": [r.sol1, r.sol2], "label": int(r.label)}
        for i, r in enumerate(df.itertuples(index=False))
    ]


def arc_easy_test():
    df = _parquet(ARC_EASY, "test_file")
    out = []
    for r in df.itertuples(index=False):
        labels = list(r.choices["label"])
        out.append({
            "id": r.id,
            "question": r.question,
            "choices": list(r.choices["text"]),
            "choice_labels": labels,
            "label": labels.index(r.answerKey),
        })
    return out


def word_ngrams(text, n):
    words = re.findall(r"\w+", text.lower())
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def task_example_hash(ex):
    return sha256_text(json.dumps({k: ex[k] for k in sorted(ex) if k != "id"}, sort_keys=True))
