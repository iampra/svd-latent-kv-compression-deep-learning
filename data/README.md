# Experiment data

Use `data/raw/` for optional local source files and
`data/processed/llama/{1b,3b}/` for token-block JSON. Generated corpora are ignored
by Git. The runner needs actual `calibration.json` and `heldout.json`; creating
empty files or directories does not prepare data.

From the repository root in Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-llama-data.txt
.\.venv\Scripts\hf.exe auth login
.\.venv\Scripts\python.exe -m runner.prepare_llama_data --model 1b
```

Alternatively, place `HF_TOKEN=...` (or `hf_token=...`) in the repository-root
`.env` file; preparation and model runs load it automatically. Existing
`HF_TOKEN` environment variables take precedence. `.env` is ignored by Git,
and credential values are never printed or copied into run manifests.

The login must have authorized access to `meta-llama/Llama-3.2-1B`. Preparation
loads only its pinned tokenizer, not model weights. It streams enough of the
first pinned C4 English training shard for 32 unique 1024-token calibration
windows and tokenizes 16 consecutive WikiText-2 raw test blocks. This bounded
default is an initial experiment, not full benchmark perplexity. Use
`--evaluation-blocks 0` for every complete 1024-token test block; the final short
tail is dropped and each block is scored independently.

The C4 pool uses the first qualifying unique documents in shard order with a
seeded window per document, not a uniform sample over the full corpus. The
runner samples eight pool blocks separately for each calibration seed. Dataset
revisions, tokenizer revision, selection policy, record indices, window offsets,
input hashes and evaluation scope are recorded in the JSON and preparation
manifest. Original sources:

- https://huggingface.co/datasets/allenai/c4
- https://huggingface.co/datasets/Salesforce/wikitext

Existing files are preserved. Use `--output-root OTHER_DIRECTORY` for a distinct
preparation. Change `--model 3b` for the other checkpoint. No synthetic data or
alternate tokenizer is substituted when authentication/downloads fail.

After preparing 1B inputs:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_llama.ps1 -Python .\.venv\Scripts\python.exe -Models 1b -Device auto -Calibration .\data\processed\llama\1b\calibration.json -Evaluation .\data\processed\llama\1b\heldout.json
```
