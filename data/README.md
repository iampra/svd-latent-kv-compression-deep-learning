# data

Owner: Member 3. Fixed raw examples shared by every family (task O1). Tokenization is model-specific; the raw text is not.

## Sources (pinned in `sources.py`, protocol `data-v1`)

| Use | Source | Revision | Size |
|---|---|---|---|
| Calibration (seeds 0, 1, 2) | `allenai/c4` `en/c4-train.00000-of-01024.json.gz` | `1588ec45` | 128 docs per seed |
| Development | `allenai/c4` `en/c4-validation.00000-of-00008.json.gz` | `1588ec45` | 32 docs |
| Final perplexity | `Salesforce/wikitext` `wikitext-2-raw-v1` test | `b08601e0` | full test set |
| Final task accuracy | `baber/piqa` validation (lm-eval's parquet copy) | `142f6d73` | 1838 |
| Final task accuracy | `allenai/ai2_arc` ARC-Easy test | `210d026f` | 2376 |

## Construction

- **C4 pool:** the first 50,000 documents of the train shard, keeping documents of at least 7,000 characters that produce ≥ 1024 tokens under the OPT tokenizer and share no 13-word n-gram with WikiText-2 test. 2,386 documents qualify.
- **Calibration seed s:** `random.Random(s).sample` of 128 documents from that pool. Seeds may share a few documents (6–8 per pair).
- **Dev:** the first 32 qualifying documents of the C4 validation shard. It is disjoint from calibration by split.
- **Sequences:** each document is tokenized with the model's tokenizer (default special tokens) and cut to its first 1024 tokens.
- **WikiText-2:** rows joined with `"\n\n"`, tokenized once, and split into non-overlapping 1024-token windows. The trailing partial window is dropped. OPT gets 280 windows.

## Usage

```python
from data import load
seqs = load.calibration_sequences(tokenizer, seed=0)   # LongTensor [128, 1024]
dev = load.dev_sequences(tokenizer)                   # [32, 1024]
windows = load.wikitext2_windows(tokenizer)           # [n, 1024]
piqa = load.piqa_examples(); arc = load.arc_easy_examples()
```

Every loader checks SHA-256 hashes against `manifests/`. Raw C4 text is cached in `data/cache/`, which is gitignored and rebuilt by streaming the pinned shard when missing.

## Member 2 pilot preparation

The authoritative final experiment protocol is the fixed shared manifests above.
`runner.prepare_llama_data` remains available only for bounded early pilots;
its 32-document pool and 16-window evaluation subset are not interchangeable
with the shared 128-document-per-seed/full-evaluation protocol. See the research
runner for experiments using shared raw documents and recorded scope.

Put `HF_TOKEN=...` or `hf_token=...` in the repository-root `.env` to use local
Hugging Face credentials. These values are loaded without printing and `.env`
is ignored by Git. Prepared pilot token JSON under `data/processed/` is also
ignored. Model/tokenizer access permissions still apply.
