"""Commandes d'administration HTTP : charger, decharger, annuler, arreter, journal, acces loopback.

Vrai serveur et vrai Engine, sur le faux runner. Le mode du faux runner vient d'un fichier `mode.txt`
pose dans le dossier du modele. Aucune attente a delai fixe : `wait_loaded` ou une boucle bornee.
"""

import http.client
import json
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import one.server as server
import pytest
from one.activity import Activity
from one.app import Engine
from one.config import Config
from one.supervisor import Runner

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]


def make_model(root: Path, name: str, mode: str = "gen") -> str:
    folder = root / name
    folder.mkdir()
    (folder / "mode.txt").write_text(mode, encoding="utf-8")
    return str(folder)


def factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE), mode], {"MLX_WORLD_SIZE": "1"})


def call(base: str, method: str, path: str, payload=None) -> tuple[int, str, str]:
    """Requete HTTP reelle, corps lu en entier. Rend (statut, type, corps)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read().decode("utf-8")
    finally:
        conn.close()


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    status, _, raw = call(base, method, path, payload)
    return status, json.loads(raw)


def state(base: str) -> dict:
    return js(base, "GET", "/admin/state")[1]


def complete(base: str, **extra) -> tuple[int, dict]:
    return js(base, "POST", "/v1/chat/completions", {"model": "x", "messages": MESSAGES, **extra})


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} non atteint en {TIMEOUT} s")


@pytest.fixture
def admin(serve):
    """Serveur sur un Engine qui charge les faux runners. Chaque runner est arrete a la fin du test."""
    engine = Engine(Config(), runner_factory=factory, load_timeout_s=TIMEOUT)
    base = serve(engine)
    yield base, engine
    engine.shutdown()


# --- cycle de vie du modele -----------------------------------------------------------------


def test_load_complete_unload_cycle(admin, tmp_path):
    base, engine = admin
    status, obj = js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert (status, obj) == (202, {"status": "loading", "model": "m1"})
    assert engine.wait_loaded(TIMEOUT)

    s = state(base)
    assert (s["runner"], s["model"], s["error"]) == ("ready", "m1", None)
    assert js(base, "GET", "/v1/models")[1]["data"][0]["id"] == "m1"
    status, obj = complete(base)
    assert status == 200
    assert "choices" in obj

    assert js(base, "POST", "/admin/unload") == (200, {"status": "absent"})
    s = state(base)
    assert (s["runner"], s["model"]) == ("absent", None)
    status, obj = complete(base)
    assert (status, obj["error"]["type"]) == (503, "no_model_loaded")


def test_second_load_stops_the_first(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert engine.wait_loaded(TIMEOUT)
    first = engine.runner

    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m2")})
    assert engine.wait_loaded(TIMEOUT)
    assert not first.alive
    s = state(base)
    assert (s["runner"], s["model"]) == ("ready", "m2")


def test_failed_load_sets_error_then_next_good_load_clears_it(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "bad", "die")})
    assert engine.wait_loaded(TIMEOUT)
    s = state(base)
    assert s["runner"] == "error"
    assert isinstance(s["error"], str) and s["error"]
    assert "error" in [e["kind"] for e in js(base, "GET", "/admin/activity")[1]["events"]]

    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "good")})
    assert engine.wait_loaded(TIMEOUT)
    s = state(base)
    assert (s["runner"], s["model"], s["error"]) == ("ready", "good", None)


def test_load_and_unload_are_busy_while_loading(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "late", "lateready")})
    wait_until(lambda: state(base)["runner"] == "loading", "chargement en cours")

    status, obj = js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert (status, obj["error"]["type"]) == (409, "busy")
    status, obj = js(base, "POST", "/admin/unload")
    assert (status, obj["error"]["type"]) == (409, "busy")

    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["runner"] == "ready"


def test_bad_load_requests_are_400(admin, tmp_path):
    base, engine = admin
    for payload in ({}, {"model": 42}, {"model": str(tmp_path / "absent")}):
        status, obj = js(base, "POST", "/admin/load", payload)
        assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert not engine.loading
    assert state(base)["runner"] == "absent"


# --- arret et reprise du service -------------------------------------------------------------


def test_stop_refuses_inference_then_start_restores_it(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert engine.wait_loaded(TIMEOUT)

    assert js(base, "POST", "/admin/stop") == (200, {"server": "stopped"})
    s = state(base)
    assert (s["server"], s["model"], s["runner"]) == ("stopped", "m1", "ready")

    status, obj = complete(base)
    assert (status, obj["error"]["type"]) == (503, "server_stopped")
    status, ctype, _ = call(
        base, "POST", "/v1/chat/completions", {"model": "x", "messages": MESSAGES, "stream": True}
    )
    assert (status, ctype.startswith("application/json")) == (503, True)

    assert js(base, "POST", "/admin/start") == (200, {"server": "running"})
    assert state(base)["server"] == "running"
    assert complete(base)[0] == 200


# --- annulation ------------------------------------------------------------------------------


def test_cancel_ends_a_streaming_request(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert engine.wait_loaded(TIMEOUT)

    directive = "test:" + json.dumps({"n_tokens": 400, "delay": 0.05})
    result = {}

    def stream_request():
        payload = {"model": "x", "messages": MESSAGES, "stream": True, "session_id": directive}
        result["reply"] = call(base, "POST", "/v1/chat/completions", payload)

    worker = threading.Thread(target=stream_request)
    worker.start()
    wait_until(lambda: engine.runner.state == "busy", "requete active")
    assert js(base, "POST", "/admin/cancel") == (200, {"status": "ok"})

    worker.join(TIMEOUT * 2)
    assert not worker.is_alive()
    status, _, raw = result["reply"]
    assert status == 200
    blocks = [block for block in raw.split("\n\n") if block]
    assert blocks[-1] == "data: [DONE]"
    last = json.loads(blocks[-2][len("data: ") :])
    assert last["choices"][0]["finish_reason"] == "cancelled"


def test_cancel_with_nothing_active_is_ok(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert engine.wait_loaded(TIMEOUT)
    assert js(base, "POST", "/admin/cancel") == (200, {"status": "ok"})


# --- journal ---------------------------------------------------------------------------------


def test_activity_order_and_since(admin, tmp_path):
    base, engine = admin
    js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})
    assert engine.wait_loaded(TIMEOUT)
    assert complete(base)[0] == 200
    js(base, "POST", "/admin/unload")

    events = js(base, "GET", "/admin/activity")[1]["events"]
    assert [e["kind"] for e in events] == ["load", "loaded", "request", "done", "unload"]
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(set(seqs))

    later = js(base, "GET", f"/admin/activity?since={events[1]['seq']}")[1]["events"]
    assert [e["kind"] for e in later] == ["request", "done", "unload"]
    assert js(base, "GET", "/admin/activity?since=abc")[0] == 400


def test_activity_is_bounded_and_seq_never_reused():
    log = Activity()
    for _ in range(600):
        log.add("request")
    events = log.since()
    assert len(events) == 500
    assert events[0]["seq"] == 101
    assert events[-1]["seq"] == 600


def test_activity_refuses_unknown_kind():
    with pytest.raises(ValueError):
        Activity().add("inconnu")


def test_activity_since_returns_later_events_in_order():
    log = Activity()
    assert [log.add("load"), log.add("loaded"), log.add("unload")] == [1, 2, 3]
    assert [e["seq"] for e in log.since(1)] == [2, 3]
    assert log.since(3) == []
    assert [e["kind"] for e in log.since()] == ["load", "loaded", "unload"]
    assert log.since()[0]["detail"] == {}


# --- acces loopback --------------------------------------------------------------------------


def test_admin_is_refused_from_non_loopback(admin, monkeypatch):
    base, _ = admin
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    assert js(base, "GET", "/admin/state")[0] == 403
    status, obj = js(base, "POST", "/admin/load", {"model": "x"})
    assert (status, obj["error"]["type"]) == (403, "forbidden")
    assert js(base, "GET", "/health")[0] == 200
    assert js(base, "GET", "/v1/models")[0] == 200


@pytest.mark.parametrize("host", ["127.0.0.1", "127.5.5.5", "::1", "::ffff:127.0.0.1"])
def test_loopback_addresses(host):
    assert server._is_loopback(host)


@pytest.mark.parametrize("host", ["192.168.1.10", "10.0.0.1", "::ffff:10.0.0.1", "pas-une-adresse"])
def test_other_addresses_are_not_loopback(host):
    assert not server._is_loopback(host)


def test_a_load_over_an_unkillable_runner_ends_in_error(admin, tmp_path):
    """L'ancien runner survit a SIGKILL : le chargement s'arrete en erreur, il ne reste pas bloque."""
    from one.supervisor import RunnerError, unkillable_message

    base, engine = admin
    assert js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m1")})[0] == 202
    assert engine.wait_loaded(TIMEOUT)
    old = engine.runner

    def stuck_stop(grace_s=10):
        raise RunnerError(unkillable_message(4242))

    old.stop = stuck_stop
    assert js(base, "POST", "/admin/load", {"model": make_model(tmp_path, "m2")})[0] == 202
    wait_until(lambda: not engine._loading, "fin du chargement")
    s = state(base)
    assert s["runner"] == "absent"
    assert "redemarrer le Mac" in s["error"]
    del old.stop
    old.stop()
