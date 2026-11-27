"""Generation du superviseur : file, serialisation, annulation, mort et arret du runner."""

import sys
import threading
import time
from pathlib import Path

import pytest
from one.supervisor import Runner, RunnerError

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"
TIMEOUT = 5.0


def make_runner():
    return Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1"})


@pytest.fixture
def runners():
    made = []

    def make():
        runner = make_runner()
        made.append(runner)
        return runner

    yield make
    for runner in made:
        runner.stop(grace_s=2)


def start_gen(runner, request):
    """Appelle generate() dans un thread qui consomme l'iterateur. Rend un handle."""
    box = {"events": [], "error": None}

    def run():
        try:
            for event in runner.generate(request):
                box["events"].append(event)
        except Exception as exc:  # remonte au test dans finish()
            box["error"] = exc

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    return thread, box


def finish(handle, timeout=TIMEOUT):
    """Attend la fin de la requete ; un iterateur bloque fait echouer le test."""
    thread, box = handle
    thread.join(timeout)
    if thread.is_alive():
        pytest.fail(f"iterateur bloque plus de {timeout} s, recu jusqu'ici : {box['events']}")
    if box["error"] is not None:
        raise box["error"]
    return box["events"]


def wait_for(predicate, what, timeout=TIMEOUT):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f"{what} non atteint en {timeout} s")


def has_event(runner, kind, rid):
    return any(e.get("event") == kind and e.get("id") == rid for e in runner.events)


def kinds(events):
    """Types des evenements, sans la trace `got` du faux runner."""
    return [e["event"] for e in events if e["event"] != "got"]


def index_of(events, predicate):
    return next(i for i, e in enumerate(events) if predicate(e))


def test_tokens_then_done(runners):
    r = runners()
    r.start(timeout_s=10)
    assert r.last_tps is None
    events = finish(start_gen(r, {"id": "a", "n_tokens": 3}))
    assert kinds(events) == ["token", "token", "token", "done"]
    assert all(e["id"] == "a" for e in events)
    assert events[-1]["finish_reason"] == "stop"
    assert r.last_tps == 12.5
    assert r.state == "ready"
    assert r.queue_depth == 0


def test_request_reaches_runner_and_tool_calls_come_back(runners):
    r = runners()
    r.start(timeout_s=10)
    calls = [{"name": "meteo", "arguments": {"ville": "Lyon"}}]
    request = {
        "id": "t",
        "messages": [{"role": "user", "content": "salut"}],
        "tools": [],
        "max_tokens": 64,
        "temperature": 0.7,
        "top_p": 0.9,
        "session_id": "s1",
        "echo_tool_calls": calls,
    }
    events = finish(start_gen(r, request))
    assert events[0] == {"event": "got", "cmd": "gen", "id": "t"}
    assert events[-1]["event"] == "done"
    assert events[-1]["tool_calls"] == calls


def test_two_requests_from_two_threads_run_one_after_the_other(runners):
    r = runners()
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 6, "delay": 0.1})
    wait_for(lambda: has_event(r, "token", "a"), "premier token de a")
    b = start_gen(r, {"id": "b", "n_tokens": 2, "delay": 0.02})
    wait_for(lambda: r.queue_depth == 1, "b en file")
    assert r.state == "busy"

    ev_a = finish(a)
    ev_b = finish(b)
    assert kinds(ev_a) == ["token"] * 6 + ["done"]
    assert kinds(ev_b) == ["token"] * 2 + ["done"]

    events = r.events
    assert not [e for e in events if e["event"] == "overlap"]
    done_a = index_of(events, lambda e: e["event"] == "done" and e["id"] == "a")
    got_b = index_of(events, lambda e: e["event"] == "got" and e["id"] == "b")
    assert done_a < got_b
    assert r.queue_depth == 0
    assert r.state == "ready"


def test_cancel_active_request_gives_done_cancelled(runners):
    r = runners()
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 50, "delay": 0.05})
    wait_for(lambda: has_event(r, "token", "a"), "premier token de a")
    r.cancel()
    events = finish(a)
    assert events[-1] == {"event": "done", "id": "a", "finish_reason": "cancelled"}
    assert len(kinds(events)) < 52
    assert r.state == "ready"


def test_cancel_queued_request_gives_single_done_cancelled(runners):
    r = runners()
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 6, "delay": 0.1})
    wait_for(lambda: has_event(r, "token", "a"), "premier token de a")
    b = start_gen(r, {"id": "b", "n_tokens": 3})
    wait_for(lambda: r.queue_depth == 1, "b en file")

    r.cancel("b")
    assert r.queue_depth == 0
    assert finish(b) == [{"event": "done", "id": "b", "finish_reason": "cancelled"}]
    assert not [e for e in r.events if e.get("id") == "b"]

    ev_a = finish(a)
    assert ev_a[-1]["event"] == "done" and ev_a[-1]["finish_reason"] == "stop"


def test_runner_death_fails_active_and_queued_then_restart(runners):
    r = runners()
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 5, "delay": 0.5, "die_after": 1})
    wait_for(lambda: has_event(r, "token", "a"), "premier token de a")
    b = start_gen(r, {"id": "b", "n_tokens": 2})
    wait_for(lambda: r.queue_depth == 1, "b en file avant la mort")

    ev_a = finish(a)
    ev_b = finish(b)
    assert ev_a[-1] == {"event": "error", "id": "a", "error": "runner died"}
    assert ev_b == [{"event": "error", "id": "b", "error": "runner died"}]
    assert r.state == "error"

    z = finish(start_gen(r, {"id": "z"}))
    assert z == [{"event": "error", "id": "z", "error": "runner died"}]

    r.start(timeout_s=10)
    ok = finish(start_gen(r, {"id": "c", "n_tokens": 2}))
    assert kinds(ok) == ["token", "token", "done"]
    assert r.state == "ready"


def test_runner_error_event_ends_request_and_next_one_runs(runners):
    r = runners()
    r.start(timeout_s=10)
    failed = finish(start_gen(r, {"id": "f", "fail": True}))
    assert kinds(failed) == ["error"]
    assert failed[-1] == {"event": "error", "id": "f", "error": "boom"}
    assert r.state == "ready"

    ok = finish(start_gen(r, {"id": "g", "n_tokens": 1}))
    assert kinds(ok) == ["token", "done"]
    assert r.state == "ready"


def test_stop_during_generation_fails_active_and_queued(runners):
    r = runners()
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 50, "delay": 0.1})
    wait_for(lambda: has_event(r, "token", "a"), "premier token de a")
    b = start_gen(r, {"id": "b", "n_tokens": 2})
    wait_for(lambda: r.queue_depth == 1, "b en file")

    r.stop(grace_s=5)
    ev_a = finish(a)
    ev_b = finish(b)
    assert ev_a[-1] == {"event": "error", "id": "a", "error": "runner stopped"}
    assert ev_b == [{"event": "error", "id": "b", "error": "runner stopped"}]
    assert r.state == "absent"


def test_generate_before_start_raises(runners):
    r = runners()
    with pytest.raises(RunnerError):
        r.generate({"id": "x"})
