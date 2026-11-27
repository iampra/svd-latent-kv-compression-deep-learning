"""The operator-amended guard keeps the 90 C stop, caps the raised stop and needs approval."""
import argparse

import pytest

from scripts import gpu_guard_operator as op


def options(tmp_path, **kw):
    base = dict(gpu=0, stop_c=88, consecutive=2, immediate_c=90, pause_c=83, resume_c=76, interval=1, max_pause_seconds=1800,
                operator_approved="operator test", log=str(tmp_path / "g.csv"), command=["--", "python", "-V"])
    base.update(kw)
    return argparse.Namespace(**base)


def patch(monkeypatch, readings, polls=99):
    monkeypatch.setattr(op.sys, "platform", "linux")
    values = iter(readings)
    monkeypatch.setattr(op, "sample_temperature", lambda _: next(values))
    class Job:
        pid, n = 9, 0
        def poll(self):
            self.n += 1
            return None if self.n <= polls else 0
        def wait(self): return 0
    events = []
    monkeypatch.setattr(op.subprocess, "Popen", lambda *a, **k: Job())
    monkeypatch.setattr(op, "descendants", lambda pid: [pid])
    monkeypatch.setattr(op, "signal_all", lambda pids, sig: events.append(sig))
    monkeypatch.setattr(op, "stop_group", lambda p: events.append("stop"))
    monkeypatch.setattr(op.time, "sleep", lambda _: None)
    return events


@pytest.mark.parametrize("kw,match", [(dict(stop_c=95, immediate_c=95), "<=94"), (dict(stop_c=94, immediate_c=96, pause_c=None), "immediate_c <= 95"), (dict(operator_approved=""), "operator-approved"),
                                      (dict(pause_c=88), "resume_c < pause_c < stop_c")])
def test_rejects_unsafe_or_unapproved_settings(monkeypatch, tmp_path, kw, match):
    patch(monkeypatch, [50])
    with pytest.raises(ValueError, match=match):
        op.run(options(tmp_path, **kw))


def test_ninety_still_stops_immediately(monkeypatch, tmp_path):
    events = patch(monkeypatch, [50, 90])
    assert op.run(options(tmp_path)) == 2
    assert events == ["stop"]


def test_raised_ceiling_pauses_instead_of_stopping_at_85(monkeypatch, tmp_path):
    events = patch(monkeypatch, [50, 85, 86, 84, 76], polls=4)
    assert op.run(options(tmp_path)) == 0
    assert events == [op.signal.SIGSTOP, op.signal.SIGCONT]
    assert "approved=operator test" in (tmp_path / "g.csv").read_text()


def test_backstop_mode_rides_firmware_throttle_and_stops_only_when_sustained(monkeypatch, tmp_path):
    args = dict(stop_c=94, consecutive=5, immediate_c=95, pause_c=None, resume_c=None)
    events = patch(monkeypatch, [50] + [93] * 20, polls=20)
    assert op.run(options(tmp_path, **args)) == 0
    assert events == []
    events = patch(monkeypatch, [50, 94, 94, 94, 94, 93, 94, 94, 94, 94, 94])
    assert op.run(options(tmp_path / "b", **args)) == 2
    assert events == ["stop"]
    events = patch(monkeypatch, [50, 95])
    assert op.run(options(tmp_path / "c", **args)) == 2
    assert events == ["stop"]
