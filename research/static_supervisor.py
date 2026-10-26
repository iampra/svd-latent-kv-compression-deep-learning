"""Durable local supervisor: wait for an existing worker, resume, then report."""
import argparse
import ctypes
from ctypes import wintypes
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from research.common import write_json

ROOT=Path("results/research/static-deployment")


def wait_for_original(pid):
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x100000,False,pid)
    if not handle:return
    try:
        while kernel.WaitForSingleObject(handle,0)==258:
            time.sleep(5)
    finally:kernel.CloseHandle(handle)


def run(wait_pid=None):
    ROOT.mkdir(parents=True,exist_ok=True)
    lock=ROOT/"supervisor.lock"
    try:
        with lock.open("x",encoding="utf-8") as stream:stream.write(str(os.getpid()))
    except FileExistsError:raise RuntimeError("Supervisor lock already exists; inspect its PID before restarting")
    try:
        write_json(ROOT/"supervisor.json",{"pid":os.getpid(),"waiting_for_pid":wait_pid,"state":"waiting" if wait_pid else "running"})
        if wait_pid:wait_for_original(wait_pid)
        for attempt in range(3):
            subprocess.run([sys.executable,"-m","research.static_report"],check=True)
            if (ROOT/"completion.json").exists():break
            write_json(ROOT/"supervisor.json",{"pid":os.getpid(),"state":"running","attempt":attempt+1})
            with (ROOT/f"supervised-quality-{attempt}.log").open("w",encoding="utf-8") as log:
                result=subprocess.run([sys.executable,"-u","-m","research.static_followup","quality"],stdout=log,stderr=subprocess.STDOUT)
            if result.returncode and attempt==2:raise RuntimeError("Quality worker failed three times; retained logs require inspection")
        subprocess.run([sys.executable,"-m","research.static_report"],check=True)
        state="complete" if (ROOT/"completion.json").exists() else "incomplete"
        write_json(ROOT/"supervisor.json",{"pid":os.getpid(),"state":state})
    except Exception as exc:
        write_json(ROOT/"supervisor.json",{"pid":os.getpid(),"state":"failed","error_type":type(exc).__name__,"error":str(exc)})
        subprocess.run([sys.executable,"-m","research.static_report"],check=False)
        raise
    finally:lock.unlink(missing_ok=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--wait-pid",type=int)
    run(parser.parse_args().wait_pid)
