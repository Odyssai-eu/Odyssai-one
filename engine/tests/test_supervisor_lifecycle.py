import subprocess
import sys
import time
from pathlib import Path

import pytest
from one.supervisor import Runner, RunnerError, runner_command

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"


def make_runner(mode, extra=None):
    env = {"MLX_WORLD_SIZE": "1"}
    if extra:
        env.update(extra)
    return Runner([sys.executable, str(FAKE), mode], env)


def spy_popen(monkeypatch) -> list[subprocess.Popen]:
    """Keep every `Popen` created during the test. Returns the list, whose last item is the most recent."""
    made: list[subprocess.Popen] = []
    real = subprocess.Popen

    class Spy(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(subprocess, "Popen", Spy)
    return made


def assert_tubes_closed(proc: subprocess.Popen) -> None:
    assert proc.stdin.closed
    assert proc.stdout.closed
    assert proc.stderr.closed


def test_ready_received():
    r = make_runner("ready")
    event = r.start(timeout_s=10)
    assert event["event"] == "ready"
    assert r.state == "ready"
    assert r.alive
    r.stop(grace_s=5)
    assert not r.alive


def test_death_before_ready_raises_with_stderr():
    r = make_runner("die")
    with pytest.raises(RunnerError) as exc:
        r.start(timeout_s=10)
    assert "fake runner error" in str(exc.value)
    assert r.state == "error"


def test_timeout_before_ready():
    r = make_runner("hang")
    with pytest.raises(RunnerError) as exc:
        r.start(timeout_s=0.5)
    assert "timeout" in str(exc.value)
    assert r.state == "error"
    assert not r.alive


def test_clean_stop():
    r = make_runner("ready")
    r.start(timeout_s=10)
    r.stop(grace_s=5)
    assert not r.alive
    assert r.state == "absent"
    assert r.returncode == 0


def test_death_before_ready_is_seen_at_once():
    r = make_runner("die")
    t0 = time.monotonic()
    with pytest.raises(RunnerError):
        r.start(timeout_s=30)
    assert time.monotonic() - t0 < 5


def test_late_ready_within_the_deadline_is_not_killed():
    # The deadline covers interpreter startup plus the fake runner's 0.3 s: a 20 ms margin
    # made this test fail as soon as the machine was loaded.
    r = make_runner("lateready")
    event = r.start(timeout_s=5)
    assert event["event"] == "ready"
    assert r.alive
    r.stop(grace_s=5)


def test_stop_lets_the_runner_exit_by_itself_after_bye():
    r = make_runner("slowbye")
    r.start(timeout_s=10)
    r.stop(grace_s=5)
    assert r.returncode == 0  # exited on its own, not via SIGTERM


def test_stop_ignores_stop_killed_after_grace():
    r = make_runner("ignore")
    r.start(timeout_s=10)
    t0 = time.monotonic()
    r.stop(grace_s=0.5)
    elapsed = time.monotonic() - t0
    assert 0.5 <= elapsed < 5  # not before the grace period, not long after
    assert r.returncode == -15
    assert not r.alive
    assert r.state == "absent"


def test_non_json_line_ignored():
    r = make_runner("nonjson")
    event = r.start(timeout_s=10)
    assert event["event"] == "ready"
    assert all(isinstance(e, dict) for e in r.events)
    r.stop(grace_s=5)


def test_runner_command_env():
    command, env = runner_command("/usr/bin/python3", "/tmp/model-test")
    assert command[0] == "/usr/bin/python3"
    assert command[1].endswith("runner.py")
    assert env["MLX_WORLD_SIZE"] == "1"
    assert env["MLX_RANK"] == "0"
    assert env["RUNNER_MODEL"] == str(Path("/tmp/model-test").resolve())
    assert env["RUNNER_MODE"] == "tensor"
    assert env["RUNNER_BATCH"] == "0"
    assert env["HF_HUB_OFFLINE"] == "1"
    assert env["MLX_METAL_FAST_SYNCH"] == "1"


def test_command_that_cannot_be_launched_raises_runner_error():
    r = Runner(["/nonexistent/odyssai-one-python"], {})
    with pytest.raises(RunnerError):
        r.start(timeout_s=5)
    assert r.state == "error"
    assert not r.alive


def test_tubes_closed_after_stop():
    r = make_runner("ready")
    r.start(timeout_s=10)
    proc = r._proc
    r.stop(grace_s=5)
    assert_tubes_closed(proc)


def test_tubes_closed_after_stop_kills_the_runner(monkeypatch):
    r = make_runner("ignore")
    r.start(timeout_s=10)
    proc = r._proc
    r.stop(grace_s=0.5)
    assert proc.returncode == -15  # killed by the supervisor, not exited on its own
    assert_tubes_closed(proc)


def test_tubes_closed_after_death_before_ready(monkeypatch):
    made = spy_popen(monkeypatch)
    r = make_runner("die")
    with pytest.raises(RunnerError) as exc:
        r.start(timeout_s=10)
    assert "fake runner error" in str(exc.value)  # the end of stderr was indeed read before closing
    assert_tubes_closed(made[-1])


def test_a_runner_that_survives_sigkill_is_reported_not_awaited(monkeypatch):
    # Seen on 2026-12-11: a runner stuck in the kernel (state `E`) after endless Metal work.
    # `stop` must not wait for it without limit: it raises, the state becomes `error`.
    import one.supervisor as supervisor

    monkeypatch.setattr(supervisor, "KILL_WAIT_S", 0.1)
    r = make_runner("ignore")
    r.start(timeout_s=10)
    proc = r._proc
    real_wait, real_poll = proc.wait, proc.poll

    def wait(timeout=None):
        assert timeout is not None, "unbounded wait on a process"
        raise subprocess.TimeoutExpired(proc.args, timeout)

    proc.wait, proc.poll = wait, lambda: None
    try:
        with pytest.raises(RunnerError, match="restart the Mac"):
            r.stop(grace_s=0.1)
        assert r.state == "error"
    finally:
        proc.wait, proc.poll = real_wait, real_poll
        proc.kill()
        proc.wait()
