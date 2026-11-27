"""The guard's decisions can be checked without pretending this host has CUDA."""
import argparse
import subprocess

import pytest

from scripts import gpu_guard


def options(tmp_path):
    return argparse.Namespace(gpu=0, stop_c=85, interval=1,
        log=str(tmp_path / "guard.csv"), command=["--", "python", "-m", "research.gpu_queue"])


def test_refuses_hot_start_without_launch(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_guard.sys, "platform", "linux")
    monkeypatch.setattr(gpu_guard, "sample_temperature", lambda gpu: 86)
    monkeypatch.setattr(gpu_guard.subprocess, "Popen", lambda *a, **k: pytest.fail("job launched"))
    with pytest.raises(RuntimeError, match="refusing to start"):
        gpu_guard.run(options(tmp_path))


@pytest.mark.parametrize("readings,expected", [([45, 85, 86], "stop"),
                                                 ([45, 90], "stop"),
                                                 ([45, None], "monitor_failed")])
def test_heat_or_monitor_failure_interrupts_own_job(monkeypatch, tmp_path, readings, expected):
    monkeypatch.setattr(gpu_guard.sys, "platform", "linux")
    values = iter(readings)
    def sample(_):
        value = next(values)
        if value is None:
            raise subprocess.TimeoutExpired("nvidia-smi", 5)
        return value
    class Job:
        def poll(self): return None
    job = Job()
    events = []
    monkeypatch.setattr(gpu_guard, "sample_temperature", sample)
    monkeypatch.setattr(gpu_guard.subprocess, "Popen", lambda *a, **k: job)
    monkeypatch.setattr(gpu_guard, "stop_group", lambda p: events.append(p))
    monkeypatch.setattr(gpu_guard.time, "sleep", lambda _: None)
    assert gpu_guard.run(options(tmp_path)) == 2
    assert events == [job]
    assert expected in (tmp_path / "guard.csv").read_text()


def test_disallows_raising_default_ceiling(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_guard.sys, "platform", "linux")
    args = options(tmp_path)
    args.stop_c = 86
    with pytest.raises(ValueError, match="threshold"):
        gpu_guard.run(args)


def thermostat(tmp_path):
    args = options(tmp_path)
    args.pause_c, args.resume_c, args.hot_interval, args.max_pause_seconds = 78, 68, 1, 1800
    return args


def test_thermostat_pauses_then_resumes_without_stopping(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_guard.sys, "platform", "linux")
    readings = iter([50, 70, 79, 75, 68, 72])
    monkeypatch.setattr(gpu_guard, "sample_temperature", lambda _: next(readings))
    class Job:
        pid, polls = 4242, 0
        def poll(self):
            self.polls += 1
            return None if self.polls <= 5 else 0
        def wait(self): return 0
    sent = []
    monkeypatch.setattr(gpu_guard.subprocess, "Popen", lambda *a, **k: Job())
    monkeypatch.setattr(gpu_guard, "descendants", lambda pid: [pid, pid + 1])
    monkeypatch.setattr(gpu_guard, "signal_all", lambda pids, sig: sent.append((tuple(pids), sig)))
    monkeypatch.setattr(gpu_guard, "stop_group", lambda p: pytest.fail("stopped"))
    monkeypatch.setattr(gpu_guard.time, "sleep", lambda _: None)
    assert gpu_guard.run(thermostat(tmp_path)) == 0
    assert sent == [((4242, 4243), gpu_guard.signal.SIGSTOP), ((4242, 4243), gpu_guard.signal.SIGCONT)]
    events = [line.split(",")[-1] for line in (tmp_path / "guard.csv").read_text().splitlines()[1:]]
    assert events == ["start", "sample", "pause", "sample", "resume", "sample"]


def test_hard_stop_still_applies_and_continues_paused_job_first(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_guard.sys, "platform", "linux")
    readings = iter([50, 80, 85, 86])
    monkeypatch.setattr(gpu_guard, "sample_temperature", lambda _: next(readings))
    class Job:
        pid = 7
        def poll(self): return None
    order = []
    monkeypatch.setattr(gpu_guard.subprocess, "Popen", lambda *a, **k: Job())
    monkeypatch.setattr(gpu_guard, "descendants", lambda pid: [pid])
    monkeypatch.setattr(gpu_guard, "signal_all", lambda pids, sig: order.append(sig))
    monkeypatch.setattr(gpu_guard, "stop_group", lambda p: order.append("stop"))
    monkeypatch.setattr(gpu_guard.time, "sleep", lambda _: None)
    assert gpu_guard.run(thermostat(tmp_path)) == 2
    assert order == [gpu_guard.signal.SIGSTOP, gpu_guard.signal.SIGCONT, "stop"]


def test_thermostat_rejects_unsafe_settings(monkeypatch, tmp_path):
    monkeypatch.setattr(gpu_guard.sys, "platform", "linux")
    monkeypatch.setattr(gpu_guard, "sample_temperature", lambda _: 50)
    args = thermostat(tmp_path)
    args.pause_c = 85
    with pytest.raises(ValueError, match="resume_c < pause_c < stop_c"):
        gpu_guard.run(args)


@pytest.mark.skipif(gpu_guard.sys.platform != "linux", reason="uses /proc and POSIX signals")
def test_descendants_and_signals_reach_workers_in_other_sessions():
    import time as real_time
    # A parent that starts a grandchild in its own session, as the queue does for jobs.
    parent = subprocess.Popen([gpu_guard.sys.executable, "-c",
        "import subprocess,sys,time;subprocess.Popen([sys.executable,'-c','import time;time.sleep(60)'],"
        "start_new_session=True);time.sleep(60)"], start_new_session=True)
    try:
        for _ in range(50):
            tree = gpu_guard.descendants(parent.pid)
            if len(tree) == 2:
                break
            real_time.sleep(0.1)
        assert len(tree) == 2
        state = lambda pid: open(f"/proc/{pid}/stat").read().rsplit(")", 1)[1].split()[0]
        gpu_guard.signal_all(tree, gpu_guard.signal.SIGSTOP)
        real_time.sleep(0.2)
        assert all(state(pid) == "T" for pid in tree)
        gpu_guard.signal_all(tree, gpu_guard.signal.SIGCONT)
        real_time.sleep(0.2)
        assert all(state(pid) in "SR" for pid in tree)
    finally:
        gpu_guard.signal_all(gpu_guard.descendants(parent.pid)[::-1], gpu_guard.signal.SIGKILL)
        parent.wait()
