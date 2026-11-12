# Llama integration runner (Member 2)

From the repository root, install `requirements-llama.txt` in an isolated Python
environment. Python 3.13, Torch 2.10.0 and Transformers 5.1.0 are tested. CPU is
sufficient for tests; a suitable CUDA Torch wheel makes pretrained runs practical.

```powershell
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-llama.txt
./.venv/Scripts/python.exe -m pytest tests/allocation tests/llama -q
./.venv/Scripts/python.exe -m runner.llama smoke
```

The smoke command downloads nothing. It runs a tiny randomly initialized Llama
with GQA and Llama 3 rotary scaling, verifies the adapter, then exercises all
three allocation methods at three budgets and three calibration seeds. Its
quality numbers have no pretrained-model interpretation.

For pretrained runs, provide authorized Hub access to the gated Meta checkpoints
and tokenized calibration/evaluation JSON from the pinned tokenizer:

If the JSON files do not exist yet, follow `data/README.md` or run
`python -m runner.prepare_llama_data --model 1b` after installing
`requirements-llama-data.txt` and logging in with authorized model access.
The helper prepares actual C4/WikiText-2 inputs and records its subset scope.

```powershell
python -m runner.llama run --config configs/llama/1b.json --calibration calibration.json --evaluation heldout.json --output results/llama/1b-run --device cuda
python -m runner.llama run --config configs/llama/3b.json --calibration calibration.json --evaluation heldout.json --output results/llama/3b-run --device cuda
```

Use `--device cpu` if desired. Input shape:

```json
{"source":"dataset name/revision and tokenizer revision","split":"calibration","input_ids":[[1,2,3]]}
```

Each block must contain exactly the configured sequence length; the example only
illustrates the structure. Use a pool of more than 8 calibration blocks for the
default 8-block samples. Evaluation uses every supplied held-out block. Exact
overlap is rejected, but split provenance must also ensure no broader leakage.
Each block starts with an empty cache. NLL sums next-token cross entropy and
divides by the number of targets, not by the number of sequences.

The runner exports factors, spectra, parity checks, calibration sensitivities,
allocation ranks, bytes, metrics and provenance. Use an empty output directory;
existing results are preserved. `--factors DIR` reuses factors after checking
the directory's manifest, model revision and per-file hashes. It never downloads
datasets or substitutes prompts. Full checkpoint runs can take substantial time:
loss sensitivity evaluates every unit/rank across every calibration seed.

On Linux/WSL, `scripts/run_llama.sh` launches both checkpoints sequentially with
separate output directories and persistent logs. It validates the environment
and local token JSON, runs the correctness tests and smoke check, then starts
the pretrained runs. Set up your Python environment and authorized Hub access
first. From the repository root:

```bash
python3 -m pip install -r requirements-llama.txt
hf auth login
tmux new -s llama
bash scripts/run_llama.sh --calibration /path/to/calibration.json --evaluation /path/to/heldout.json
```

Detach with `Ctrl-b`, then `d`; reattach with `tmux attach -t llama`. The launcher
prints its unique run directory under `results/llama/runs/`; `run.log` contains
the combined output and `logs/1b.log` / `logs/3b.log` contain model-specific logs.
Keep the session's shell open after failures to inspect the error.

Use `--models 1b` or `--models 3b` for one checkpoint, `--device cuda:0` to select
a GPU, `--device cpu` for FP32 CPU runs, or `--python /path/to/venv/bin/python`
to select an environment. The default `--device auto` chooses CUDA when
available, otherwise CPU. The CUDA path requires BF16 support. Model-specific
token JSON files can be supplied in separate invocations. Every invocation
creates a new directory; this launcher does not resume partial experiments.

Windows users can run the equivalent PowerShell launcher directly. From the
repository root, create a Windows venv (activation is optional):

```powershell
py -m venv .venv-llama
.\.venv-llama\Scripts\python.exe -m pip install -r requirements-llama.txt
.\.venv-llama\Scripts\hf.exe auth login
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_llama.ps1 -Python .\.venv-llama\Scripts\python.exe -Calibration C:\data\calibration.json -Evaluation C:\data\heldout.json
```

Use `-SmokeOnly` instead of `-Calibration`/`-Evaluation` for a download-free CPU
test without data or Hub login. `-Models 1b`, `-Device cpu` and `-OutputDir PATH`
are supported. CPU automatically uses FP32. The launcher preserves logs and
uses a unique run directory. Keep the PowerShell window open and prevent sleep
while experiments run; this Windows launcher runs in the foreground. The
execution-policy override applies only to the new PowerShell process.
