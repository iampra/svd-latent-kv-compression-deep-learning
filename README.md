# KV-Cache Compression — 3-Member Project

For the pending GPU experiments and whole-project report, start with
[`GPU_AGENT_HANDOFF.md`](GPU_AGENT_HANDOFF.md). It includes the CUDA-only queue,
frozen experiment configs, artifact audits, runtime limits and export checks.

The integrated CPU research extension (DeepSeek distill/Math parent, speech,
video, hypotheses and reproducible commands) is documented in
[`research/README.md`](research/README.md). Generated completion records distinguish
finished pilots from the full benchmarks still requiring additional compute.

## Owners
- Member 1 (Pranav) — Qwen2.5 family + compression subsystem
- Member 2          — Llama 3.2 family + allocation + integration
- Member 3          — OPT family + evaluation + analysis

## Folder ownership
| Path | Owner |
|---|---|
| `compression/`, `cache/`, `adapters/qwen25/`, `tests/compression/`, `tests/qwen25/`, `configs/qwen25/`, `results/qwen25/`, `docs/families/qwen25.md` | Member 1 |
| `allocation/`, `schemas/`, `protocol/`, `runner/`, `adapters/llama/`, `tests/allocation/`, `tests/llama/`, `configs/llama/`, `results/llama/`, `docs/families/llama.md` | Member 2 |
| `evaluation/`, `data/`, `analysis/`, `adapters/opt/`, `tests/evaluation/`, `tests/opt/`, `configs/opt/`, `results/opt/`, `docs/families/opt.md` | Member 3 |

Member 2's Llama implementation and shared allocators are described in
[`runner/README.md`](runner/README.md). Run `python -m runner.llama smoke` for
download-free CPU validation, or use the pinned 1B/3B configs with authorized
checkpoint access and real calibration/evaluation inputs. Pretrained Llama
experiment results remain pending; tiny-model validation is recorded separately.
