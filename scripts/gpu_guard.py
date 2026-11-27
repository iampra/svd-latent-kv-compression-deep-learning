"""Linux CUDA job wrapper: sample temperature and stop its own process on heat/monitor failure.

This is a conservative software stop, not a hardware safety certification.
Use the queue's Python process directly so its SIGINT handler can stop its job group.

Optional thermostat (--pause-c/--resume-c): trades time for power without changing
any GPU setting. At the pause temperature every process under the managed job,
including queue workers in their own sessions, is SIGSTOPped; the GPU drains its
queued work and idles. At the resume temperature they are SIGCONTed. Computation
is unchanged; only wall time grows. The hard stop above is unaffected.
"""
import argparse
from datetime import datetime, timezone
import os
from pathlib import Path
import signal
import subprocess
import sys
import time


def sample_temperature(gpu_index):
    result = subprocess.run(["nvidia-smi", "-i", str(gpu_index),
        "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=True)
    rows = result.stdout.strip().splitlines()
    if len(rows) != 1:
        raise ValueError("Expected exactly one GPU temperature reading")
    value = int(rows[0].strip())
    if not 0 <= value <= 120:
        raise ValueError("Invalid GPU temperature reading")
    return value


def descendants(pid):
    """All live processes under pid (inclusive), from /proc; workers may use other sessions."""
    children = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
        except OSError:
            continue
        ppid = int(stat[stat.rindex(")") + 2:].split()[1])
        children.setdefault(ppid, []).append(int(entry.name))
    found, pending = [], [pid]
    while pending:
        current = pending.pop()
        found.append(current)
        pending.extend(children.get(current, []))
    return found


def signal_all(pids, sig):
    for pid in pids:
        try:
            os.kill(pid, sig)
        except ProcessLookupError:
            pass


def stop_group(proc):
    if proc.poll() is not None:
        return proc.returncode
    # Queue catches SIGINT, terminates the active worker process group, and saves state.
    os.killpg(proc.pid, signal.SIGINT)
    try:
        return proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        # If the queue itself is stuck, terminate it. An active worker may have a
        # separate session; do not claim all work stopped until it is inspected.
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            return proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            return proc.wait()


def run(args):
    if sys.platform != "linux":
        raise RuntimeError("GPU guard runs on Linux only")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.interval < 1 or not 1 <= args.stop_c <= 85:
        raise ValueError("Supply a command, interval >=1 second and stop threshold <=85 C")
    path = Path(args.log)
    if path.exists():
        raise ValueError("Use a fresh telemetry log; prior evidence is preserved")
    path.parent.mkdir(parents=True, exist_ok=True)
    initial = sample_temperature(args.gpu)
    if initial >= args.stop_c:
        raise RuntimeError(f"GPU already at {initial} C; refusing to start")
    pause_c = getattr(args, "pause_c", None)
    resume_c = getattr(args, "resume_c", None)
    if pause_c is not None and not (resume_c is not None and resume_c < pause_c < args.stop_c):
        raise ValueError("Thermostat needs resume_c < pause_c < stop_c")
    hot_interval = getattr(args, "hot_interval", 2)
    max_pause = getattr(args, "max_pause_seconds", 1800)
    with path.open("x", encoding="utf-8", newline="\n") as log:
        log.write("timestamp_utc,gpu_index,temperature_c,event\n")
        log.write(f"{datetime.now(timezone.utc).isoformat()},{args.gpu},{initial},start\n")
        log.flush()
        proc = subprocess.Popen(command, start_new_session=True)
        consecutive = 0
        reason = None
        paused, paused_since = [], None
        try:
            while proc.poll() is None:
                time.sleep(hot_interval if pause_c is not None and not paused else args.interval)
                try:
                    temperature = sample_temperature(args.gpu)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    reason = "monitor_failed"
                    log.write(f"{datetime.now(timezone.utc).isoformat()},{args.gpu},,{reason}:{type(exc).__name__}\n")
                    log.flush()
                    break
                consecutive = consecutive + 1 if temperature >= args.stop_c else 0
                reason = "stop" if temperature >= 90 or consecutive >= 2 else "sample"
                event = reason
                if reason == "sample" and pause_c is not None:
                    if not paused and temperature >= pause_c:
                        paused, paused_since, event = descendants(proc.pid), time.monotonic(), "pause"
                        signal_all(paused, signal.SIGSTOP)
                    elif paused and temperature <= resume_c:
                        signal_all(paused, signal.SIGCONT)
                        paused, event = [], "resume"
                    elif paused and time.monotonic() - paused_since > max_pause:
                        reason, event = "stop", "pause_timeout"
                log.write(f"{datetime.now(timezone.utc).isoformat()},{args.gpu},{temperature},{event}\n")
                log.flush()
                if reason == "stop":
                    break
        except KeyboardInterrupt:
            reason = "operator_interrupt"
        if paused:
            # A stopped process cannot run its SIGINT handler; continue everything first.
            signal_all(paused + descendants(proc.pid), signal.SIGCONT)
        if reason in {"stop", "monitor_failed", "operator_interrupt"}:
            print(f"GPU guard: {reason}; interrupting managed job", file=sys.stderr, flush=True)
            stop_group(proc)
            return 2
        return proc.wait()

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--stop-c", type=int, default=85, help="Two consecutive samples; 90 C stops immediately")
    p.add_argument("--interval", type=int, default=10)
    p.add_argument("--log", required=True)
    p.add_argument("--pause-c", type=int, help="Optional thermostat: pause the job tree at this temperature")
    p.add_argument("--resume-c", type=int, help="Resume the paused job tree at or below this temperature")
    p.add_argument("--hot-interval", type=int, default=2, help="Sampling seconds while running with a thermostat")
    p.add_argument("--max-pause-seconds", type=int, default=1800, help="Stop if cooling to resume-c takes longer")
    p.add_argument("command", nargs=argparse.REMAINDER)
    sys.exit(run(p.parse_args()))
