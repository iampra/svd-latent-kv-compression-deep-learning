"""One sequential CPU queue; resumable workers and visible failure state."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from research.common import write_json
from research.static_supervisor import wait_for_original

OUT = Path("results/research/cpu-queue")


def run(wait_pid=None):
    OUT.mkdir(parents=True,exist_ok=True)
    lock=OUT/"queue.lock"
    with lock.open("x",encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    try:
        write_json(OUT/"state.json",{"pid":os.getpid(),"state":"waiting" if wait_pid else "running","wait_pid":wait_pid})
        if wait_pid:
            wait_for_original(wait_pid)
        jobs=[("tasks",["research.task_followup"]),
              ("half-storage-wikitext",["research.cpu_queue","--half-quality"]),
              ("full-opt125",["research.full_opt_cpu"]),
              ("qwen05-reference-reuse",["research.reuse_qwen_reference"]),
              ("qwen05-quartergrid",["research.run_text","--config","configs/research/qwen05_quartergrid_cpu.json"]),
              ("report",["research.task_report"])]
        completed={
            "tasks":Path("results/research/task-followup/completion.json"),
            "half-storage-wikitext":Path("results/research/static-deployment/full-wikitext2/half_storage/completion.json"),
            "full-opt125":Path("results/opt/opt125-full-cpu/completion.json"),
            "qwen05-quartergrid":Path("results/research/qwen05-quartergrid-cpu/completion.json")}
        for name,arguments in jobs:
            if name in completed and completed[name].exists():
                continue
            write_json(OUT/"state.json",{"pid":os.getpid(),"state":"running","job":name})
            with (OUT/(name+".log")).open("a",encoding="utf-8") as log:
                subprocess.run([sys.executable,"-u","-m"]+arguments,
                               stdout=log,stderr=subprocess.STDOUT,check=True)
        write_json(OUT/"state.json",{"pid":os.getpid(),"state":"complete"})
    except Exception as exc:
        write_json(OUT/"state.json",{"pid":os.getpid(),"state":"failed","error":str(exc)})
        with (OUT/"report-on-failure.log").open("a",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-m","research.task_report"],stdout=log,stderr=subprocess.STDOUT,check=False)
        raise
    finally:
        lock.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--wait-pid",type=int)
    parser.add_argument("--half-quality",action="store_true")
    parser.add_argument("--allow-cpu",action="store_true",help="Explicitly resume the archival CPU queue")
    args=parser.parse_args()
    if args.half_quality:
        gate=Path("results/research/task-followup/half_storage/verification.json")
        if not gate.exists() or not json.loads(gate.read_text())["passed"]:
            raise ValueError("Half-storage pretrained gate is required")
        from research.static_followup import quality_child
        quality_child("half_storage")
    else:
        if not args.allow_cpu:
            parser.error("Pending work moved to research.gpu_queue; use --allow-cpu only to explicitly resume historical CPU work")
        run(args.wait_pid)
