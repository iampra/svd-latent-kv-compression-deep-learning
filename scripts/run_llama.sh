#!/usr/bin/env bash
# Run from Linux/WSL (inside tmux if desired). Never prints authentication tokens.
set -Eeuo pipefail

usage() {
    cat <<'HELP'
Usage: bash scripts/run_llama.sh --calibration FILE --evaluation FILE [options]

Required inputs are local token-block JSON files for the pinned Llama tokenizer.
Each block must contain 1024 tokens; calibration needs more than 8 blocks.

Options:
  --models both|1b|3b   Checkpoints to run sequentially (default: both)
  --device DEVICE      auto, cpu, cuda or cuda:N (default: auto)
  --python EXECUTABLE  Python from your prepared environment (default: python3)
  --output-dir DIR     Parent for a new, unique run directory
                       (default: results/llama/runs)
  --help               Print this help

Install requirements-llama.txt first, using a Torch build suitable for your GPU.
Authenticate with `hf auth login` first if the gated models are not cached.
CPU selects FP32 model/cache; CUDA keeps the pinned BF16 configuration.
Every invocation starts a new run; partial experiments are not resumed.
HELP
}

calibration=""
evaluation=""
models="both"
device="auto"
python_bin="python3"
output_parent="results/llama/runs"

while (($#)); do
    case "$1" in
        --help|-h) usage; exit 0 ;;
        --calibration|--evaluation|--models|--device|--python|--output-dir)
            if (($# < 2)) || [[ -z "$2" || "$2" == --* ]]; then
                printf 'Missing value for %s\n' "$1" >&2
                exit 2
            fi
            case "$1" in
                --calibration) calibration="$2" ;;
                --evaluation) evaluation="$2" ;;
                --models) models="$2" ;;
                --device) device="$2" ;;
                --python) python_bin="$2" ;;
                --output-dir) output_parent="$2" ;;
            esac
            shift 2 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ -z "$calibration" || -z "$evaluation" ]]; then
    usage >&2
    exit 2
fi
case "$models" in
    both) model_list=(1b 3b) ;;
    1b|3b) model_list=("$models") ;;
    *) printf '%s\n' '--models must be both, 1b or 3b' >&2; exit 2 ;;
esac
if [[ "$device" != auto && "$device" != cpu && ! "$device" =~ ^cuda(:[0-9]+)?$ ]]; then
    printf '%s\n' '--device must be auto, cpu, cuda or cuda:N' >&2
    exit 2
fi
command -v "$python_bin" >/dev/null || { printf 'Python not found: %s\n' "$python_bin" >&2; exit 2; }

# Resolve user paths before moving to the repository root.
calibration="$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$calibration")"
evaluation="$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$evaluation")"
output_parent="$("$python_bin" -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$output_parent")"
# A relative Python path must also survive the change of working directory.
python_bin="$("$python_bin" -c 'import sys; print(sys.executable)')"
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd -- "$script_dir/.."
[[ -r "$calibration" ]] || { printf 'Cannot read calibration file: %s\n' "$calibration" >&2; exit 2; }
[[ -r "$evaluation" ]] || { printf 'Cannot read evaluation file: %s\n' "$evaluation" >&2; exit 2; }

mkdir -p -- "$output_parent"
run_dir="$(mktemp -d "$output_parent/llama-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")"
mkdir -p -- "$run_dir/configs" "$run_dir/logs"
exec > >(tee "$run_dir/run.log") 2>&1
trap 'rc=$?; printf "FAILED (exit %s). Outputs and logs: %s\n" "$rc" "$run_dir" >&2; exit "$rc"' ERR
trap 'printf "Interrupted. Outputs and logs: %s\n" "$run_dir" >&2; exit 130' INT
trap 'printf "Terminated. Outputs and logs: %s\n" "$run_dir" >&2; exit 143' TERM
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

printf 'Run directory: %s\n' "$run_dir"
printf 'Started: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"

# Fail before downloads/SVD if versions, inputs or requested device are invalid.
"$python_bin" -u -m runner.llama_preflight "$device" "$calibration" "$evaluation" "$run_dir" "${model_list[@]}"

IFS= read -r device < "$run_dir/device.txt"
printf '\nRunning CPU correctness tests and smoke validation...\n'
"$python_bin" -m pytest tests/allocation tests/llama -q
"$python_bin" -m runner.llama smoke --output "$run_dir/smoke"

for model in "${model_list[@]}"; do
    printf '\nStarting %s on %s at %s\n' "$model" "$device" "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    "$python_bin" -u -m runner.llama run \
        --config "$run_dir/configs/$model.json" \
        --calibration "$calibration" \
        --evaluation "$evaluation" \
        --output "$run_dir/$model" \
        --device "$device" 2>&1 | tee "$run_dir/logs/$model.log"
done

printf '\nCompleted: %s\nResults: %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$run_dir"
