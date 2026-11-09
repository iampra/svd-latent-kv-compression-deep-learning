# A hypothesis-led KV compression study

The subsequent static deployment work is described in
[STATIC_REPRODUCTION.md](STATIC_REPRODUCTION.md), with its frozen design in
[STATIC_PLAN.md](STATIC_PLAN.md). Its separate report distinguishes completed
memory measurements from the long full-corpus quality run.

Start with [the frozen plan](PLAN.md), then read the [research story](RESEARCH_STORY.md)
and [generated outcome tables](../results/research/analysis/TABLES.md).
[Experiments and pending tasks](EXPERIMENTS.md), [methods](METHODS.md), and
[self-review](SELF_REVIEW.md) provide the audit details. The separate branch is
`research/kv-compression-reasoning-multimodal`. Main and the teammate's `yash`
branch were fetched and inspected; substantive OPT/data/evaluation work was
merged rather than recreated. See [the branch audit](../docs/model_selection_review.md)
for the earlier integration review, not the latest run-completion status.

The question is whether loss-calibrated rank allocation preserves quality better
than singular-value energy at the **same actual cache payload**. The experiment
does not claim that a finite grid search finds the best possible research method.

## Why these models

| Checkpoint | Scientific role | Benefit and boundary |
|---|---|---|
| Imported OPT-1.3B | MHA, learned positions, existing full protocol | A substantial completed teammate baseline; imported GPU results are audited, not independently rerun here |
| Qwen2.5-Math-1.5B | Actual parent of the selected reasoning distill | Establishes a relevant base-model comparison within CPU RAM; does not isolate post-training causally |
| DeepSeek-R1-Distill-Qwen-1.5B | Reasoning-tuned GQA decoder | Tests whether calibration transfers to a differently trained checkpoint; this is Qwen attention, not DeepSeek's native MLA |
| Whisper-tiny | Encoder/decoder speech recognition | Tests real speech and self-/cross-cache accounting on CPU; compresses decoder self-KV only |
| SmolVLM2-500M-Video-Instruct | Vision-conditioned text decoder | Enables an actual-frame, matched-vs-text calibration pilot; teacher preservation is not video-QA accuracy |

The goal is informative architectural and task contrasts that can run locally.
Adding several similarly sized chat models would consume calibration time without
resolving the project's main uncertainty. These choices also expose distinct
failure modes: tiny calibration, output-length censoring, modality shift, and
non-target memory. They are a justified portfolio, not an exhaustive model search.

## Windows reproduction

Use the repository virtual environment. With its dependencies already installed:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run_research.ps1 `
  -Python ".\.venv\Scripts\python.exe"
```

The script runs studies sequentially to bound RAM, keeps logs, resumes saved
sensitivity trials, skips completed studies, and regenerates analysis. Do not
launch it while another copy is writing the same run directories. No tmux is
needed on Windows; keep the terminal/session alive. Interrupted trials resume
from the last atomically saved unit. Downloads use immutable revisions in source
and configs; credentials may be supplied through ignored `.env` as `HF_TOKEN`
or `hf_token`. Do not commit that file.

For a fresh environment, install a CPU Torch/torchvision pair using the official
CPU wheel index, then the research dependencies:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\python.exe -m pip install -r requirements-research.txt
```

Exact installed package versions are recorded in the final environment snapshot.
Model/data caches and factors are ignored; manifests, hashes, metrics and small
per-example artifacts are retained. Original imported requirements and recorded
runtime versions differ; do not infer a tested environment from loose dependency
minimums alone.

The launcher skips committed completed outputs. For independent execution,
preserve those original artifacts, copy the text configs with new `output` and
`factor_directory` paths, and use new `--output` paths for speech, video and
reasoning. Do not mix outputs from different environments, source versions or
specifications into a partially completed run. The default launcher supports
resumption of this declared study; skipping completed rows is not a new replication.

## Interpreting completion

`results/research/analysis/study_status.json` is generated from completion files,
not optimistic prose. A completed CPU pilot is not a completed full benchmark.
Text uses 1 calibration document per seed, 128 tokens and 12 held-out windows;
speech uses 6 calibration and 8 evaluation recordings; video uses 1 calibration
and 3 held-out fixture clips. Reasoning is a four-question bounded diagnostic.
At the minimum 25% grid budget all units have the same forced minimum rank,
so that endpoint cannot distinguish the allocation strategies.

A full shared-protocol text calibration trial processes `128*1024` input
tokens, versus `1*128` here: 1024 times the calibration token count before any
additional rank trials or context-dependent attention cost. This is why full
protocol execution remains a substantial compute task rather than a box that
can be checked by relabeling the CPU pilot.

See [amendments](AMENDMENTS.md) for failed controls and scope changes and
[skills/provenance](SKILLS.md) for the online research procedures used.

## If GPU access becomes available

First spend compute on stronger evidence: the full shared 128-document/1024-token
protocol for the parent/distill pair and a third architecture; longer generated
reasoning with multiple samples; a real video-QA benchmark; and audio with more
speakers. A 24 GB GPU is a sensible target for the small text pair, with batch-1
peak-memory profiling before a full run. It does not imply every larger model
fits. CPU wall times here overlap and cannot support GPU throughput claims.

Then test architecture novelty. [DeepSeek-V2-Lite's model card](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)
describes 16B total/2.4B active parameters, native MLA, and single-40-GB-GPU
deployment. Its approximate weight payload is 64 GB FP32 or 32 GB BF16 **before**
workspaces and factors. Sparse active parameters do not remove the need to store
the other experts. It is unsuitable for this 32 GB FP32 CPU setup. A 48 GB GPU
would provide a more useful starting margin than 24 GB, subject to profiling.
Its shared latent and positional cache requires a new adapter and a fair native
MLA baseline; applying the Qwen independent-K/V adapter would answer the wrong
architectural question.

The native-MLA follow-up asks whether **additional** post-training compression
helps an already trained latent bottleneck. Keep the positional component
explicit and compare against native MLA at matched total bytes. A smaller
independent K/V rank cannot simply be substituted for a shared MLA latent.

[Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)
is a useful larger audio-understanding extension. The card lists about 8B total
parameters, so FP32 weights alone approach 32 GB; the encoder, factors and
workspaces exceed that simple estimate. Prefer a profiled 48 GB GPU experiment
with audio-QA outcomes, separately reporting encoder features, self-/cross-KV
where applicable, and total peak memory. No large-model result is inferred from
our Whisper or SmolVLM pilots. Larger capacity is useful only if it resolves
these scientific questions, rather than replacing controls with a model name.

Whisper's untargeted cross-cache result motivates a different audio architecture.
The [Qwen2-Audio implementation](https://github.com/huggingface/transformers/blob/v5.1.0/src/transformers/models/qwen2_audio/modeling_qwen2_audio.py)
inserts projected audio features into decoder input embeddings. We therefore
infer that compressing its self-cache could target an audio-conditioned prefix,
rather than only Whisper's short transcript self-cache. That is a useful new
memory/quality question, not a measured Qwen2-Audio result from this study.
# GPU handoff and historical CPU execution

Pending experiments now target GPU execution. Start with
[GPU_AGENT_HANDOFF.md](../GPU_AGENT_HANDOFF.md) and the frozen
`configs/research/gpu/suite.json`. The report builder is `research.project_report`.
The CPU continuation was stopped on November 9 at the user's request.
See [CPU_QUEUE.md](CPU_QUEUE.md) for the historical jobs, status, resumption and
deadline guard, and [CPU_COMPLETION_PLAN.md](CPU_COMPLETION_PLAN.md) for the frozen
task and half-storage comparison. The GPU runs are additional work in progress;
the earlier completed pilot and static deployment evidence remains preserved.
