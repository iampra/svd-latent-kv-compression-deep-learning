# Brev GPU session: approved October 27

Status update, October 27: GPU access is unavailable and the user has returned
the project to CPU-only execution. No instance was launched and no GPU work is
running. The setup/pilot files below are retained as dormant preparation, not
executed experiments. Local validation passed 84 tests with the CUDA hardware
test skipped; that does not establish CUDA correctness.

User selected the no-stop/start MassedCompute option shown at $1.06/hour:
one L40S 48GB (verify selected GPU label), 72GB RAM, 12 CPUs, 625GB SSD.
Use existing organization org-3LHQBSv5jcmkTsKhLy4NYn7n9iC. Do not create a new
organization or add payment/auto-recharge settings. Credits and availability
must be visible before provisioning. No instance has yet been provisioned.

Prepare code locally before paid runtime. Start with the pinned CUDA 12.8
PyTorch 2.10.0 wheel, Transformers 5.1.0, FP32 eager attention and TF32 disabled.
Keep model/data pins, all numerical gates and actual byte checks. CPU jobs and
their outputs remain separate. Never copy .env or credentials into an archive.

First run the qwen05 pilot: four seed0 C4 documents, 1024 tokens, full and half
ranks, synchronized CUDA timing after warmup, allocator peaks, full-rank and
cached/reset numerical gate. The pilot is calibration/throughput evidence,
not held-out quality or proof of equivalent CPU/GPU results. Then profile
math15/distill15 if the first gate passes. Preserve failed gates without raising
tolerances or automatically launching subsequent experiments.

CUDA testing is pending access to the instance. Local CPU regression tests
cannot establish CUDA correctness. Larger sweeps need their own frozen CUDA
configs/output paths after measured runtime/credit checks. GPU support in
run_text is explicit; all existing CPU configs still default to CPU.

Remote commands from the repository directory:

```bash
bash scripts/setup_brev_gpu.sh
bash scripts/pilot_brev_gpu.sh qwen05
```

Before deletion: copy results, logs, source/config commit and generated factor
files to the local research workspace; compare SHA256 manifests on both sides;
confirm needed experiments completed or explicitly stopped. Only then delete
the instance, as the user requested. Do not delete it solely because a process
exited: errors and incomplete evidence also require retrieval. Ending a process
does not end VM billing. No automatic deletion mechanism has been installed.
