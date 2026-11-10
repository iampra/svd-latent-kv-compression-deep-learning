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
