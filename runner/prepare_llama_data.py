"""Prepare actual C4 calibration and WikiText-2 held-out inputs for Llama."""

import argparse
from contextlib import closing
import gzip
import hashlib
import io
import json
from pathlib import Path
import random
import urllib.request

from schemas import ExperimentConfig

C4_REPO = "allenai/c4"
C4_REVISION = "1588ec454efa1a09f29cd18ddd04fe05fc8653a2"
C4_FILE = "en/c4-train.00000-of-01024.json.gz"
WIKITEXT_REPO = "Salesforce/wikitext"
WIKITEXT_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
WIKITEXT_FILE = "wikitext-2-raw-v1/test-00000-of-00001.parquet"


def c4_documents():
    """Stream only the shard prefix needed; close the connection afterward."""
    from huggingface_hub import hf_hub_url
    url = hf_hub_url(C4_REPO, C4_FILE, repo_type="dataset", revision=C4_REVISION)
    request = urllib.request.Request(url, headers={"User-Agent": "llama-kv-data-preparation/1"})
    with urllib.request.urlopen(request, timeout=60) as response:
        with gzip.GzipFile(fileobj=response) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8") as text:
                for index, line in enumerate(text):
                    item = json.loads(line)
                    if isinstance(item.get("text"), str):
                        yield index, item["text"]


def calibration_blocks(documents, tokenizer, sequence_length, count, seed):
    """One seeded window per unique qualifying document in shard order.

    This creates a shard-prefix pool, not a uniform sample of the full corpus.
    The experiment runner draws seed-specific subsets independently.
    """
    rng = random.Random(seed)
    blocks, selected, seen_documents, seen_blocks = [], [], set(), set()
    for index, text in documents:
        if index >= 10000:
            break
        if len(text) > 500000:
            continue
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if digest in seen_documents:
            continue
        seen_documents.add(digest)
        tokens = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
        if len(tokens) < sequence_length:
            continue
        start = rng.randrange(len(tokens) - sequence_length + 1)
        block = tokens[start:start + sequence_length]
        if tuple(block) in seen_blocks:
            continue
        seen_blocks.add(tuple(block))
        blocks.append(block)
        selected.append({"record_index": index, "text_sha256": digest, "token_start": start})
        print(f"Calibration: {len(blocks)}/{count} blocks (C4 record {index})", flush=True)
        if len(blocks) == count:
            return blocks, selected
    raise ValueError(f"Only {len(blocks)} unique calibration blocks found; need {count}")


def wikitext_text():
    """Read the official small raw-v1 test Parquet shard through the Hub cache."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(WIKITEXT_REPO, WIKITEXT_FILE, repo_type="dataset", revision=WIKITEXT_REVISION)
    rows = pq.read_table(path, columns=["text"])["text"].to_pylist()
    text = "\n\n".join(row if row is not None else "" for row in rows)
    return text, hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluation_blocks(text, tokenizer, sequence_length, count):
    """Contiguous nonoverlapping windows; count=0 means all complete windows."""
    tokens = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
    available = len(tokens) // sequence_length
    wanted = available if count == 0 else count
    if not wanted or available < wanted:
        raise ValueError(f"Held-out corpus contains {available} complete blocks; need {wanted}")
    return [tokens[i * sequence_length:(i + 1) * sequence_length] for i in range(wanted)], len(tokens)


def write_pair(directory, config, calibration, evaluation, metadata):
    """Preserve preexisting files and reject exact cross-split token overlap."""
    directory = Path(directory)
    names = ("calibration.json", "heldout.json", "preparation_manifest.json")
    if any((directory / name).exists() for name in names):
        raise ValueError(f"Prepared files already exist in {directory}; reuse them or choose another output root")
    if set(map(tuple, calibration)) & set(map(tuple, evaluation)):
        raise ValueError("Calibration and held-out token blocks overlap")
    tokenizer = {"model_id": config.model_id, "revision": config.revision, "add_special_tokens": False}
    cal = {"source": f"{C4_REPO}@{C4_REVISION}/{C4_FILE}", "split": "train:calibration-prefix-pool",
           "tokenizer": tokenizer, "sequence_length": config.sequence_length,
           "preparation": metadata["calibration"], "input_ids": calibration}
    scope = "test:complete-blocks" if metadata["evaluation"]["requested_blocks"] == 0 else "test:prefix-subset"
    heldout = {"source": f"{WIKITEXT_REPO}@{WIKITEXT_REVISION}/{WIKITEXT_FILE}", "split": scope,
               "tokenizer": tokenizer, "sequence_length": config.sequence_length,
               "preparation": metadata["evaluation"], "input_ids": evaluation}
    directory.mkdir(parents=True, exist_ok=True)
    hashes = {}
    for name, value in (("calibration.json", cal), ("heldout.json", heldout)):
        payload = (json.dumps(value, indent=2, allow_nan=False) + "\n").encode("utf-8")
        with (directory / name).open("xb") as f:
            f.write(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    manifest = {"tokenizer": tokenizer, "sequence_length": config.sequence_length,
                "calibration_blocks": len(calibration), "evaluation_blocks": len(evaluation),
                "file_sha256": hashes, **metadata}
    with (directory / "preparation_manifest.json").open("x", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, allow_nan=False)
        f.write("\n")


def prepare(args):
    from runner.environment import load_hf_token
    load_hf_token()
    from transformers import AutoTokenizer
    repo = Path(__file__).resolve().parents[1]
    config = ExperimentConfig.load(repo / "configs" / "llama" / f"{args.model}.json")
    if args.calibration_blocks <= config.calibration_sequences:
        raise ValueError(f"Supply more than {config.calibration_sequences} calibration blocks for distinct seed samples")
    if args.evaluation_blocks < 0 or args.seed < 0:
        raise ValueError("evaluation-blocks and seed must be nonnegative")
    destination = Path(args.output_root) / args.model
    if any((destination / n).exists() for n in ("calibration.json", "heldout.json", "preparation_manifest.json")):
        raise ValueError(f"Prepared files already exist in {destination}; reuse them or choose another output root")
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install data dependencies: python -m pip install -r requirements-llama-data.txt") from exc
    print(f"Loading pinned tokenizer: {config.model_id}@{config.revision}", flush=True)
    try:
        tokenizer = AutoTokenizer.from_pretrained(config.model_id, revision=config.revision)
    except OSError as exc:
        raise RuntimeError(
            f"Unable to load the pinned Llama tokenizer. The token's account must have approved access at "
            f"https://huggingface.co/{config.model_id}, and the token must permit reading that repository. "
            "Credentials can come from the repository .env (HF_TOKEN or hf_token) or hf auth login. "
            "For offline use, cache the pinned tokenizer first."
        ) from exc
    print("Fetching the pinned WikiText-2 raw test shard", flush=True)
    text, parquet_hash = wikitext_text()
    evaluation, total_tokens = evaluation_blocks(text, tokenizer, config.sequence_length, args.evaluation_blocks)
    print(f"Held-out: {len(evaluation)} complete blocks", flush=True)
    print("Streaming a bounded prefix of the first C4 English training shard", flush=True)
    with closing(c4_documents()) as documents:
        calibration, selected = calibration_blocks(documents, tokenizer, config.sequence_length, args.calibration_blocks, args.seed)
    metadata = {
        "calibration": {"dataset": C4_REPO, "revision": C4_REVISION, "file": C4_FILE,
                        "pool_seed": args.seed, "sampling": "first qualifying unique documents; one seeded token window each",
                        "max_record_index_exclusive": 10000, "max_document_characters": 500000, "selected": selected},
        "evaluation": {"dataset": WIKITEXT_REPO, "revision": WIKITEXT_REVISION, "file": WIKITEXT_FILE,
                       "parquet_sha256": parquet_hash, "join_separator": "\n\n", "total_source_tokens": total_tokens,
                       "requested_blocks": args.evaluation_blocks, "sampling": "consecutive nonoverlapping test-prefix blocks; drop final short tail",
                       "scope": "all complete test blocks" if args.evaluation_blocks == 0 else "test-prefix subset; not full benchmark perplexity"}}
    write_pair(destination, config, calibration, evaluation, metadata)
    print(f"Created {destination / 'calibration.json'}", flush=True)
    print(f"Created {destination / 'heldout.json'}", flush=True)
    print("Data preparation complete. You can now run scripts/run_llama.ps1.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("1b", "3b"), required=True)
    parser.add_argument("--output-root", default="data/processed/llama")
    parser.add_argument("--calibration-blocks", type=int, default=32)
    parser.add_argument("--evaluation-blocks", type=int, default=16, help="Test-prefix blocks; 0 selects all complete blocks")
    parser.add_argument("--seed", type=int, default=0)
    try:
        prepare(parser.parse_args())
    except (ValueError, RuntimeError) as exc:
        parser.exit(1, f"Data preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
