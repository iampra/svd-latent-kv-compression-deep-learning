"""Operator-amended GPU guard: two-sample stop up to 88 C, with the thermostat required.

Amendment, November 27 2026: the operator asked to raise the project's 85 C
two-sample stop after the 79/72 C thermostat ran at ~20-35% duty on the friend's
RTX 3080 Ti. Earlier OPT/Qwen runs on this card ran unguarded up to its firmware
throttle (92-93 C); NVIDIA's reference maximum is 93 C. This wrapper keeps the
90 C immediate stop, caps the two-sample stop at 88 C and requires an explicit
operator acknowledgement. It is a separate file so scripts/gpu_guard.py, whose
hash is in running jobs' resume receipts, stays unchanged. Not a hardware
safety certification.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess
import sys
import time

try:
    from scripts.gpu_guard import descendants, sample_temperature, signal_all, stop_group
except ImportError:  # run as a script: scripts/ is on sys.path
    from gpu_guard import descendants, sample_temperature, signal_all, stop_group

IMMEDIATE_STOP_C = 90
MAX_TWO_SAMPLE_STOP_C = 88


def run(args):
    if sys.platform != "linux":
        raise RuntimeError("GPU guard runs on Linux only")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not args.operator_approved:
        raise ValueError("Raising the 85 C stop needs --operator-approved with who approved it")
    if not command or args.interval < 1 or not 1 <= args.stop_c <= MAX_TWO_SAMPLE_STOP_C:
        raise ValueError(f"Supply a command, interval >=1 second and stop threshold <={MAX_TWO_SAMPLE_STOP_C} C")
    if not args.resume_c < args.pause_c < args.stop_c:
        raise ValueError("Thermostat needs resume_c < pause_c < stop_c")
    path = Path(args.log)
    if path.exists():
        raise ValueError("Use a fresh telemetry log; prior evidence is preserved")
    path.parent.mkdir(parents=True, exist_ok=True)
    initial = sample_temperature(args.gpu)
    if initial >= args.pause_c:
        raise RuntimeError(f"GPU already at {initial} C; refusing to start")
    with path.open("x", encoding="utf-8", newline="\n") as log:
        log.write("timestamp_utc,gpu_index,temperature_c,event\n")
        log.write(f"{datetime.now(timezone.utc).isoformat()},{args.gpu},{initial},"
                  f"start:stop_c={args.stop_c};pause_c={args.pause_c};resume_c={args.resume_c};"
                  f"approved={args.operator_approved.replace(',', ';')}\n")
        log.flush()
        proc = subprocess.Popen(command, start_new_session=True)
        consecutive, reason = 0, None
        paused, paused_since = [], None
        try:
            while proc.poll() is None:
                time.sleep(args.interval)
                try:
                    temperature = sample_temperature(args.gpu)
                except (OSError, ValueError, subprocess.SubprocessError) as exc:
                    reason = "monitor_failed"
                    log.write(f"{datetime.now(timezone.utc).isoformat()},{args.gpu},,{reason}:{type(exc).__name__}\n")
                    log.flush()
                    break
                consecutive = consecutive + 1 if temperature >= args.stop_c else 0
                reason = "stop" if temperature >= IMMEDIATE_STOP_C or consecutive >= 2 else "sample"
                event = reason
                if reason == "sample":
                    if not paused and temperature >= args.pause_c:
                        paused, paused_since, event = descendants(proc.pid), time.monotonic(), "pause"
                        signal_all(paused, signal.SIGSTOP)
                    elif paused and temperature <= args.resume_c:
                        signal_all(paused, signal.SIGCONT)
                        paused, event = [], "resume"
                    elif paused and time.monotonic() - paused_since > args.max_pause_seconds:
                        reason, event = "stop", "pause_timeout"
                log.write(f"{datetime.now(timezone.utc).isoformat()},{args.gpu},{temperature},{event}\n")
                log.flush()
                if reason == "stop":
                    break
        except KeyboardInterrupt:
            reason = "operator_interrupt"
        if paused:
            signal_all(paused + descendants(proc.pid), signal.SIGCONT)
        if reason in {"stop", "monitor_failed", "operator_interrupt"}:
            print(f"GPU guard: {reason}; interrupting managed job", file=sys.stderr, flush=True)
            stop_group(proc)
            return 2
        return proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--stop-c", type=int, default=88, help="Two consecutive samples; 90 C stops immediately")
    p.add_argument("--pause-c", type=int, default=83)
    p.add_argument("--resume-c", type=int, default=76)
    p.add_argument("--interval", type=int, default=2)
    p.add_argument("--max-pause-seconds", type=int, default=1800)
    p.add_argument("--operator-approved", required=True, help="Who approved the raised ceiling, recorded in the log")
    p.add_argument("--log", required=True)
    p.add_argument("command", nargs=argparse.REMAINDER)
    sys.exit(run(p.parse_args()))
