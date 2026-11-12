"""Budget-limited Linux CUDA queue with explicit dependencies and artifact audits."""
import argparse
from datetime import datetime,timezone
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

from research.common import file_hash,write_json
from research.gpu_audit import audit_job

DEFAULT_SUITE=Path("configs/research/gpu/suite.json")


def select_jobs(suite,groups,include_gated=False):
    jobs=suite["jobs"]
    by_id={j["id"]:j for j in jobs}
    if len(by_id)!=len(jobs): raise ValueError("Duplicate GPU job IDs")
    allowed={j["group"] for j in jobs}
    if groups!={"all"} and groups-allowed: raise ValueError("Unknown groups: "+str(groups-allowed))
    chosen=[j for j in jobs if (groups=={"all"} or j["group"] in groups) and (include_gated or not j["optional"])]
    priority={"core":0,"systems":1,"reasoning":2,"activation":3,"multimodal":4,"text_extended":5,"gated":6,"profiles":7}
    chosen.sort(key=lambda j:priority[j["group"]])
    result=[]; visited=set(); visiting=set()
    def visit(job):
        name=job["id"]
        if name in visiting: raise ValueError("Cycle in GPU dependencies")
        if name in visited:return
        visiting.add(name)
        for dep in job["dependencies"]:
            if dep not in by_id: raise ValueError("Unknown GPU dependency: "+dep)
            visit(by_id[dep])
        visiting.remove(name); visited.add(name); result.append(job)
    for job in chosen:visit(job)
    return result


def command_for(job):
    return [sys.executable,"-u"]+job["command"]


def execution_receipt(job,gpu):
    paths=subprocess.check_output(["git","ls-files","-z","--","*.py"]).decode().split("\0")
    files={name:file_hash(name) for name in paths if name and Path(name).is_file()}
    return {"command":job["command"],"config_sha256":file_hash(job["config"]) if job.get("config") else None,
            "source_commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
            "source_files":files,"runtime":gpu}


def validate_resume_receipt(saved,current):
    if saved["command"]!=current["command"] or saved["config_sha256"]!=current["config_sha256"] or saved["runtime"]!=current["runtime"]:
        raise ValueError("Partial job command/config/CUDA runtime changed; preserve old output and start a new study")
    for path,digest in saved["source_files"].items():
        if current["source_files"].get(path)!=digest:
            raise ValueError("Partial job source changed: "+path)


def terminate_group(proc):
    if proc is None or proc.poll() is not None:return
    try:os.killpg(proc.pid,signal.SIGTERM)
    except ProcessLookupError:return
    try:proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:os.killpg(proc.pid,signal.SIGKILL)
        except ProcessLookupError:pass
        proc.wait()


def run(args):
    suite_path=Path(args.suite)
    suite=json.loads(suite_path.read_text())
    jobs=select_jobs(suite,set(args.groups.split(",")),args.include_gated)
    if not args.run:
        for job in jobs:
            print(f"{job['id']} [{job['group']}]: "+" ".join(command_for(job)))
        print(f"{len(jobs)} jobs selected. Plan only; CUDA work not started.")
        return
    if not args.max_hours or args.max_hours<=0:
        raise ValueError("Supply --max-hours to bound this invocation's runtime")
    if os.name!="posix":
        raise RuntimeError("Run the process-group managed queue on the Linux GPU host")
    from research.cuda_runtime import hardware
    gpu=hardware()  # fails before any job on a CPU-only host
    root=Path(args.state_dir)
    root.mkdir(parents=True,exist_ok=True)
    spec={"suite_sha256":file_hash(suite_path),"configs":{j["config"]:file_hash(j["config"]) for j in suite["jobs"] if j.get("config")}}
    if (root/"suite_spec.json").exists() and json.loads((root/"suite_spec.json").read_text())!=spec:
        raise ValueError("Suite/config hashes changed; retain old session and choose a new state directory")
    write_json(root/"suite_spec.json",spec)
    lock=root/"queue.lock"
    with lock.open("x",encoding="utf-8") as stream:
        json.dump({"pid":os.getpid(),"host":socket.gethostname()},stream)
    start=time.monotonic()
    failed=False
    proc=None
    active_job=None
    try:
        for job in jobs:
            active_job=job["id"]
            if audit_job(job):continue
            out=Path(job["output"])
            receipt_path=out.with_suffix(".execution.json") if job["kind"]=="audio_manifest" else out/"execution.json"
            current_receipt=execution_receipt(job,gpu)
            if receipt_path.exists():
                validate_resume_receipt(json.loads(receipt_path.read_text()),current_receipt)
            else:
                write_json(receipt_path,current_receipt)
            remaining=args.max_hours*3600-(time.monotonic()-start)
            if remaining<=0:
                write_json(root/"state.json",{"state":"budget_exhausted","next_job":job["id"],"max_hours":args.max_hours})
                return
            write_json(root/"state.json",{"state":"running","job":job["id"],"pid":os.getpid(),"hardware":gpu,
                "started_at_utc":datetime.now(timezone.utc).isoformat(),"seconds_remaining":remaining})
            with (root/(job["id"]+".log")).open("a",encoding="utf-8") as log:
                proc=subprocess.Popen(command_for(job),stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                try:
                    code=proc.wait(timeout=remaining)
                except subprocess.TimeoutExpired:
                    terminate_group(proc)
                    write_json(root/"state.json",{"state":"budget_exhausted","job":job["id"],"max_hours":args.max_hours})
                    return
            if code:
                write_json(root/"state.json",{"state":"failed","job":job["id"],"exit_code":code,"log":str(root/(job["id"]+".log"))})
                failed=True
                raise RuntimeError(f"GPU job {job['id']} failed; preserve its log and inspect before resuming")
            if not audit_job(job):
                failed=True
                raise RuntimeError("Worker exited without complete audited artifacts: "+job["id"])
        write_json(root/"state.json",{"state":"completed_selected_jobs","jobs":[j["id"] for j in jobs],
            "unexecuted_agent_tasks":suite["agent_tasks"],"hardware":gpu})
    except BaseException as exc:
        failed=True
        terminate_group(proc)
        write_json(root/"state.json",{"state":"failed_or_interrupted","job":active_job,"type":type(exc).__name__,"message":str(exc)})
        write_json(root/"last_error.json",{"type":type(exc).__name__,"message":str(exc)})
        raise
    finally:
        lock.unlink(missing_ok=True)
        report=subprocess.run([sys.executable,"-m","research.project_report","--suite",str(suite_path)],check=False)
        if report.returncode and not failed:
            print("Project report generation failed; inspect and rerun research.project_report",file=sys.stderr)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--suite",default=str(DEFAULT_SUITE))
    parser.add_argument("--groups",default="core",help="Comma-separated groups, or all")
    parser.add_argument("--include-gated",action="store_true")
    parser.add_argument("--run",action="store_true",help="Execute; without this flag only print the plan")
    parser.add_argument("--max-hours",type=float)
    parser.add_argument("--state-dir",default="results/research/gpu/session")
    run(parser.parse_args())
