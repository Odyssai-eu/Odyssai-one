"""Live supervisor activity: per-request counters, batch sums, throughput, reset."""

import queue
import sys
import threading
import time
from pathlib import Path

import pytest
from one.app import ACTIVITY_REST, Engine
from one.config import Config
from one.supervisor import THROUGHPUT_WINDOW_S, Runner

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"
REST = {"active": 0, "waiting": 0, "prefill": None, "decode_tokens": 0, "tps": None}


class Clock:
    """Injected clock: `advance` moves time forward without waiting."""

    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, secondes):
        self.t += secondes


class RunnerWithoutProcess(Runner):
    """Runner whose process is simulated as alive: `generate` records the request without launching
    anything."""

    @property
    def alive(self):
        return True


def without_process(clock=None, batch=False):
    """Runner without a process: `generate` queues it, `_send` is replaced by a recorder."""
    env = {"RUNNER_BATCH": "1"} if batch else {}
    r = RunnerWithoutProcess([sys.executable, "-c", "pass"], env, clock=clock or time.monotonic)
    r.state = "ready"
    r.already_sent = []
    r._send = lambda obj: r.already_sent.append(obj) or True
    return r


def receive(r, event):
    """Route a runner event the way the stdout reader does, under the lock."""
    with r._lock:
        r._dispatch(event)


def lancer(r, rid):
    r.generate({"id": rid})


def test_rest_without_process():
    r = without_process()
    assert r.activity == REST


def test_engine_state_at_rest_without_runner():
    assert Engine(Config()).state()["activity"] == ACTIVITY_REST == REST


def test_engine_state_exposes_the_runner():
    horloge = Clock()
    engine = Engine(Config(), runner=without_process(clock=horloge), model_id="m")
    lancer(engine.runner, "a")
    assert engine.state()["activity"]["active"] == 1


def test_prefill_then_decoding():
    horloge = Clock()
    r = without_process(clock=horloge)
    lancer(r, "a")
    receive(r, {"event": "progress", "id": "a", "phase": "prefill", "processed": 1240, "total": 3000})
    assert r.activity == {
        "active": 1,
        "waiting": 0,
        "prefill": {"done": 1240, "total": 3000},
        "decode_tokens": 0,
        "tps": 0.0,
    }
    receive(r, {"event": "progress", "id": "a", "phase": "prefill", "processed": 3000, "total": 3000})
    assert r.activity["prefill"] == {"done": 3000, "total": 3000}
    receive(r, {"event": "token", "id": "a", "text": "x", "ntoks": 1})
    assert r.activity["prefill"] is None
    assert r.activity["decode_tokens"] == 1
    receive(r, {"event": "progress", "id": "a", "phase": "decode", "ntoks": 12, "prompt_tokens": 3000})
    assert r.activity["decode_tokens"] == 12


def test_several_batched_requests_are_summed():
    horloge = Clock()
    r = without_process(clock=horloge, batch=True)
    lancer(r, "a")
    lancer(r, "b")
    lancer(r, "c")
    receive(r, {"event": "progress", "id": "a", "phase": "prefill", "processed": 1000, "total": 2000})
    receive(r, {"event": "progress", "id": "b", "phase": "prefill", "processed": 500, "total": 1000})
    receive(r, {"event": "token", "id": "c", "text": "x", "ntoks": 7})
    act = r.activity
    assert act["active"] == 3 and act["waiting"] == 0
    assert act["prefill"] == {"done": 1500, "total": 3000}
    assert act["decode_tokens"] == 7


def test_queued_requests_are_counted_but_not_active():
    r = without_process()
    lancer(r, "a")
    lancer(r, "b")
    act = r.activity
    assert (act["active"], act["waiting"]) == (1, 1)
    assert act["decode_tokens"] == 0


def test_token_without_ntoks_leaves_the_counter_alone():
    horloge = Clock()
    r = without_process(clock=horloge)
    lancer(r, "a")
    receive(r, {"event": "token", "id": "a", "text": "old runner"})
    assert r.activity["decode_tokens"] == 0
    assert r.activity["tps"] == 0.0


def test_reset_after_done():
    horloge = Clock()
    r = without_process(clock=horloge)
    lancer(r, "a")
    receive(r, {"event": "token", "id": "a", "text": "x", "ntoks": 5})
    horloge.advance(0.5)
    receive(r, {"event": "done", "id": "a", "finish_reason": "stop", "ntoks": 5, "tps": 9.0})
    assert r.activity == REST


def test_reset_after_runner_death():
    horloge = Clock()
    r = without_process(clock=horloge)
    lancer(r, "a")
    lancer(r, "b")
    receive(r, {"event": "token", "id": "a", "text": "x", "ntoks": 5})
    with r._lock:
        r._fail_all("runner died")
    assert r.activity == REST


def test_throughput_sliding_window():
    horloge = Clock(0.0)
    assert THROUGHPUT_WINDOW_S == 2.0
    r = without_process(clock=horloge)
    lancer(r, "a")
    receive(r, {"event": "token", "id": "a", "text": "x", "ntoks": 10})  # t=0: first token
    horloge.advance(1.0)
    receive(r, {"event": "token", "id": "a", "text": "x", "ntoks": 30})  # t=1: +20
    horloge.advance(0.5)
    assert r.activity["tps"] == 20.0  # 30 tokens over 1.5 s: the period is shorter than the window
    horloge.advance(1.0)  # t=2.5: the t=0 addition leaves the window
    assert r.activity["tps"] == 10.0  # 20 tokens over 2 s
    horloge.advance(1.0)  # t=3.5: nothing left in the window
    assert r.activity["tps"] == 0.0
    assert r.activity["decode_tokens"] == 30


def test_throughput_is_null_when_nothing_is_active():
    horloge = Clock()
    r = without_process(clock=horloge)
    assert r.activity["tps"] is None
    lancer(r, "a")
    receive(r, {"event": "token", "id": "a", "text": "x", "ntoks": 4})
    horloge.advance(0.5)
    assert r.activity["tps"] == 8.0
    receive(r, {"event": "done", "id": "a", "finish_reason": "stop", "ntoks": 4})
    assert r.activity["tps"] is None


def test_a_queued_request_does_not_count_its_tokens():
    horloge = Clock()
    r = without_process(clock=horloge)
    lancer(r, "a")
    lancer(r, "b")
    receive(r, {"event": "token", "id": "b", "text": "x", "ntoks": 3})
    assert r.activity["decode_tokens"] == 0


@pytest.fixture
def runners():
    made = []

    def make(batch=False):
        env = {"MLX_WORLD_SIZE": "1", "RUNNER_BATCH": "1" if batch else "0"}
        runner = Runner([sys.executable, str(FAKE), "gen"], env)
        made.append(runner)
        return runner

    yield make
    for runner in made:
        runner.stop(grace_s=2)


def test_real_runner_counts_then_resets(runners):
    r = runners()
    r.start(timeout_s=10)
    box = []
    thread = threading.Thread(
        target=lambda: box.extend(r.generate({"id": "a", "n_tokens": 4, "prefill": 2, "delay": 0.05})),
        daemon=True,
    )
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    assert box[-1]["event"] == "done"
    assert r.activity == REST


def test_real_runner_during_the_request(runners):
    r = runners()
    r.start(timeout_s=10)
    file: queue.Queue = queue.Queue()
    thread = threading.Thread(
        target=lambda: [file.put(e) for e in r.generate({"id": "a", "n_tokens": 6, "delay": 0.2})],
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 5
    vu = None
    while time.monotonic() < deadline:
        act = r.activity
        if act["decode_tokens"] >= 1:
            vu = act
            break
        time.sleep(0.01)
    thread.join(10)
    assert vu is not None and vu["active"] == 1 and vu["tps"] is not None
    assert r.activity == REST


def test_real_runner_death_resets(runners):
    r = runners()
    r.start(timeout_s=10)
    events = list(r.generate({"id": "a", "n_tokens": 5, "delay": 0.05, "die_after": 1}))
    assert events[-1]["event"] == "error"
    time.sleep(0.2)
    assert r.activity == REST
