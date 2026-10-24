"""Pinned raw-data sources and data-protocol settings shared by every family."""

DATA_PROTOCOL_VERSION = "data-v1"

C4 = {
    "repo": "allenai/c4",
    "revision": "1588ec454efa1a09f29cd18ddd04fe05fc8653a2",
    "train_file": "en/c4-train.00000-of-01024.json.gz",
    "validation_file": "en/c4-validation.00000-of-00008.json.gz",
}
WIKITEXT2 = {
    "repo": "Salesforce/wikitext",
    "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
    "test_file": "wikitext-2-raw-v1/test-00000-of-00001.parquet",
}
PIQA = {
    "repo": "baber/piqa",
    "revision": "142f6d7367fd9877f0fb3b5734ea6a545f54cdd1",
    "validation_file": "piqa_validation.parquet",
}
ARC_EASY = {
    "repo": "allenai/ai2_arc",
    "revision": "210d026faf9955653af8916fad021475a3f00453",
    "test_file": "ARC-Easy/test-00000-of-00001.parquet",
}

SETTINGS = {
    "seq_len": 1024,
    "n_calibration": 128,
    "calibration_seeds": [0, 1, 2],
    "n_dev": 32,
    # Scan this many leading documents of the pinned C4 shard to form the pool.
    "c4_pool_docs": 50000,
    # Long enough that every family tokenizer yields >= seq_len tokens; checked at build time.
    "min_doc_chars": 7000,
    # Docs sharing any lowercase word n-gram of this length with WikiText-2 test are dropped.
    "overlap_ngram": 13,
    "wikitext_join": "\n\n",
}
