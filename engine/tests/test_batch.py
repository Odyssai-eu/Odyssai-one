"""Lot continu : le runner de conversation sert jusqu'a BATCH_SIZE requetes a la fois (reglage `batch`).

Faux runners seulement (`fake_runner.py`, mode gen, qui sait garder plusieurs generations ouvertes) : aucun
modele n'est charge. Les variables du mode lot sont celles que pose `runner_command`.
"""

import http.client
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one import config as config_module
from one.app import Busy, Engine, _default_batch_runner_factory
from one.cluster_auth import signed_request
from one.config import Config
from one.server import _Server
from one.supervisor import BATCH_SIZE, Runner, runner_command

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
BIG_RAM = 10**12
SECRET = "a1" * 32
CONFIG_TEXT = json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})
DRAFTER_TEXT = json.dumps({"model_type": "qwen3_mtp"})


# --- outils ------------------------------------------------------------------------------------


def batch_runner() -> Runner:
    return Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1", "RUNNER_BATCH": "1"})


def single_runner() -> Runner:
    return Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1", "RUNNER_BATCH": "0"})


def start_gen(runner: Runner, request: dict):
    """Consomme `generate` dans un thread. Rend (thread, boite) ; la boite porte les evenements."""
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


def finish(handle) -> list[dict]:
    thread, box = handle
    thread.join(TIMEOUT)
    assert not thread.is_alive(), f"iterateur bloque, recu : {box['events']}"
    if box["error"] is not None:
        raise box["error"]
    return box["events"]


def wait_for(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    pytest.fail(f"{what} non atteint en {TIMEOUT} s")


def gens_started(runner: Runner) -> list[str]:
    """Identifiants des `gen` que le faux runner a recus, dans l'ordre."""
    return [e["id"] for e in runner.events if e.get("event") == "got" and e.get("cmd") == "gen"]


def cancelled(rid: str) -> dict:
    return {"event": "done", "id": rid, "finish_reason": "cancelled"}


@pytest.fixture
def runners():
    made: list[Runner] = []
    yield made
    for runner in made:
        runner.stop(grace_s=2)


# --- commande et etat du runner ------------------------------------------------------------------


def test_runner_command_sets_the_batch_mode_and_its_size(tmp_path):
    _, on = runner_command("/usr/bin/python3", tmp_path, batch=True)
    _, off = runner_command("/usr/bin/python3", tmp_path)
    assert on["RUNNER_BATCH"] == "1" and off["RUNNER_BATCH"] == "0"
    assert on["RUNNER_BATCH_SIZE"] == "8" and off["RUNNER_BATCH_SIZE"] == "8"
    assert BATCH_SIZE == 8


def test_slots_and_batch_follow_the_runner_environment():
    on = Runner(["x"], {"RUNNER_BATCH": "1", "RUNNER_BATCH_SIZE": "8"})
    off = Runner(["x"], {"RUNNER_BATCH": "0", "RUNNER_BATCH_SIZE": "8"})
    assert (on.batch, on.slots) == (True, 8)
    assert (off.batch, off.slots) == (False, 1)


def test_the_default_batch_factory_builds_a_runner_in_batch_mode(tmp_path):
    runner = _default_batch_runner_factory(str(tmp_path))
    assert runner.batch is True and runner.slots == 8
    assert runner.command[1].endswith("runner.py")


# --- file de generation ------------------------------------------------------------------------


def test_batch_runs_eight_generations_at_once_and_queues_the_ninth(runners):
    r = batch_runner()
    runners.append(r)
    r.start(timeout_s=10)
    handles = [start_gen(r, {"id": f"r{i}", "n_tokens": 50, "delay": 0.05}) for i in range(9)]
    wait_for(lambda: len(gens_started(r)) == 8, "8 generations lancees")
    wait_for(lambda: r.queue_depth == 1, "la 9e requete en file")
    assert sorted(gens_started(r)) == [f"r{i}" for i in range(8)]
    assert any(e.get("event") == "overlap" for e in r.events)
    assert r.state == "busy"

    r.cancel()
    for i in range(8):
        assert finish(handles[i])[-1] == cancelled(f"r{i}")
    wait_for(lambda: "r8" in gens_started(r), "la 9e requete demarre")
    r.cancel("r8")
    assert finish(handles[8])[-1] == cancelled("r8")
    assert r.state == "ready"


def test_without_batch_only_one_generation_runs(runners):
    r = single_runner()
    runners.append(r)
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 20, "delay": 0.05})
    wait_for(lambda: gens_started(r) == ["a"], "a lancee")
    b = start_gen(r, {"id": "b", "n_tokens": 2})
    wait_for(lambda: r.queue_depth == 1, "b en file")
    assert gens_started(r) == ["a"]
    assert not any(e.get("event") == "overlap" for e in r.events)
    assert finish(a)[-1]["finish_reason"] == "stop"
    assert finish(b)[-1]["finish_reason"] == "stop"
    assert gens_started(r) == ["a", "b"]


def test_cancel_of_an_active_request_in_batch_lets_the_waiting_one_start(runners):
    r = batch_runner()
    runners.append(r)
    r.start(timeout_s=10)
    handles = [start_gen(r, {"id": f"r{i}", "n_tokens": 50, "delay": 0.05}) for i in range(8)]
    wait_for(lambda: len(gens_started(r)) == 8, "8 generations lancees")
    late = start_gen(r, {"id": "late", "n_tokens": 2})
    wait_for(lambda: r.queue_depth == 1, "late en file")

    r.cancel("r3")
    assert finish(handles[3])[-1] == cancelled("r3")
    wait_for(lambda: "late" in gens_started(r), "late demarre a la place de r3")
    assert finish(late)[-1]["finish_reason"] == "stop"

    r.cancel()
    for i in (0, 1, 2, 4, 5, 6, 7):
        assert finish(handles[i])[-1] == cancelled(f"r{i}")


def test_cancel_of_a_waiting_request_in_batch_gives_a_single_done_cancelled(runners):
    r = batch_runner()
    runners.append(r)
    r.start(timeout_s=10)
    handles = [start_gen(r, {"id": f"r{i}", "n_tokens": 50, "delay": 0.05}) for i in range(8)]
    wait_for(lambda: len(gens_started(r)) == 8, "8 generations lancees")
    z = start_gen(r, {"id": "z", "n_tokens": 3})
    wait_for(lambda: r.queue_depth == 1, "z en file")

    r.cancel("z")
    assert r.queue_depth == 0
    assert finish(z) == [cancelled("z")]
    assert "z" not in gens_started(r)

    r.cancel()
    for handle in handles:
        finish(handle)
    assert r.state == "ready"


def test_cancel_without_id_in_batch_cancels_every_active_request(runners):
    r = batch_runner()
    runners.append(r)
    r.start(timeout_s=10)
    handles = [start_gen(r, {"id": f"r{i}", "n_tokens": 50, "delay": 0.05}) for i in range(3)]
    wait_for(lambda: len(gens_started(r)) == 3, "3 generations lancees")

    r.cancel()
    for i in range(3):
        assert finish(handles[i])[-1] == cancelled(f"r{i}")
    assert r.state == "ready"


def test_runner_death_in_batch_gives_every_request_its_error(runners):
    r = batch_runner()
    runners.append(r)
    r.start(timeout_s=10)
    a = start_gen(r, {"id": "a", "n_tokens": 5, "delay": 0.3, "die_after": 1})
    b = start_gen(r, {"id": "b", "n_tokens": 5, "delay": 0.3})
    c = start_gen(r, {"id": "c", "n_tokens": 5, "delay": 0.3})
    wait_for(lambda: len(gens_started(r)) == 3, "3 generations lancees")
    for handle, rid in ((a, "a"), (b, "b"), (c, "c")):
        events = finish(handle)
        assert events[-1] == {"event": "error", "id": rid, "error": "runner died"}
    assert r.state == "error"


# --- reglage, chargement et etat ------------------------------------------------------------------


class Calls:
    def __init__(self):
        self.runner: list[str] = []
        self.batch: list[str] = []
        self.drafter: list[str] = []


def model(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(CONFIG_TEXT, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * 100)
    (folder / "mode.txt").write_text("gen", encoding="utf-8")
    return folder


def with_drafter(folder: Path) -> Path:
    draft = folder / "drafter"
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "config.json").write_text(DRAFTER_TEXT, encoding="utf-8")
    (draft / "model.safetensors").write_bytes(b"d" * 40)
    return folder


def plain_runner(path: str) -> Runner:
    return Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1"})


@pytest.fixture
def engines():
    made: list[Engine] = []
    yield made
    for engine in made:
        engine.shutdown()


@pytest.fixture
def build(tmp_path, serve, engines):
    """`build(**options)` rend (base, engine, root, calls) pour un Engine aux fabriques enregistrees."""

    def make(*, batch=False, role="replica", config_path=None, cluster_secret=None):
        calls = Calls()
        root = tmp_path / "models"

        def runner_factory(path: str) -> Runner:
            calls.runner.append(path)
            return plain_runner(path)

        def batch_factory(path: str) -> Runner:
            calls.batch.append(path)
            return Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1", "RUNNER_BATCH": "1"})

        def drafter_factory(python: str, path: str, draft: str) -> Runner:
            calls.drafter.append(path)
            return plain_runner(path)

        config = Config(models_dir=root, batch=batch, role=role, cluster_secret=cluster_secret)
        engine = Engine(
            config,
            config_path=config_path,
            runner_factory=runner_factory,
            drafter_runner_factory=drafter_factory,
            batch_runner_factory=batch_factory,
            load_timeout_s=TIMEOUT,
            ram_bytes=lambda: BIG_RAM,
            decision_pythons={"mlx": sys.executable},
            decision_probe=lambda path: {"ok": False, "error": "pas un modele de decision"},
        )
        engines.append(engine)
        return serve(engine), engine, root, calls

    return make


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def signed_post(base: str, path: str, payload: dict, secret: str) -> tuple[int, dict]:
    body = json.dumps(payload).encode("utf-8")
    request = signed_request(secret, "POST", base + path, body)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def test_batch_setting_defaults_to_false_and_must_be_a_boolean(tmp_path):
    assert Config().batch is False
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"batch": "oui"}), encoding="utf-8")
    with pytest.raises(ValueError):
        config_module.load(path)
    path.write_text(json.dumps({"batch": True}), encoding="utf-8")
    assert config_module.load(path).batch is True


def test_update_config_saves_batch_and_is_a_no_op_for_the_same_value(build, tmp_path):
    cfg_path = tmp_path / "config.json"
    _, engine, root, calls = build(config_path=cfg_path)
    engine.update_config(batch=True)
    assert config_module.load(cfg_path).batch is True

    model(root / "qwen")
    engine.load("qwen")
    assert engine.wait_loaded(TIMEOUT)
    engine.update_config(batch=True)  # meme valeur : pas d'erreur, meme charge
    with pytest.raises(Busy):
        engine.update_config(batch=False)
    assert engine.config.batch is True
    assert config_module.load(cfg_path).batch is True


def test_update_config_refuses_a_non_boolean_batch_and_an_empty_request(build):
    _, engine, _, _ = build()
    with pytest.raises(ValueError, match="batch"):
        engine.update_config(batch="oui")
    with pytest.raises(ValueError, match="batch"):
        engine.update_config()
    assert engine.config.batch is False


def test_admin_config_answers_409_while_a_model_is_loaded(build):
    base, engine, root, _ = build()
    model(root / "qwen")
    assert js(base, "POST", "/admin/load", {"model": "qwen"})[0] == 202
    assert engine.wait_loaded(TIMEOUT)
    status, body = js(base, "POST", "/admin/config", {"batch": True})
    assert (status, body["error"]["type"]) == (409, "busy")
    assert engine.config.batch is False
    assert js(base, "POST", "/admin/config", {"batch": "oui"})[0] == 400


def test_load_in_batch_uses_the_batch_factory_and_skips_the_drafter(build):
    base, engine, root, calls = build(batch=True)
    folder = with_drafter(model(root / "qwen"))
    assert js(base, "POST", "/admin/load", {"model": "qwen"})[0] == 202
    assert engine.wait_loaded(TIMEOUT)
    assert calls.batch == [str(folder.resolve())]
    assert calls.runner == [] and calls.drafter == []
    assert js(base, "GET", "/admin/state")[1]["batch"] is True
    assert js(base, "GET", "/admin/config")[1]["batch"] is True


def test_an_explicit_batch_argument_overrides_the_setting_for_one_load(build):
    _, engine, root, calls = build(batch=True)
    folder = model(root / "qwen")
    engine.load("qwen", batch=False)
    assert engine.wait_loaded(TIMEOUT)
    assert calls.runner == [str(folder.resolve())] and calls.batch == []
    assert engine.runner.batch is False
    assert engine.config.batch is True


def test_state_batch_is_false_without_a_conversation_runner(build):
    _, engine, _, _ = build(batch=True)
    assert engine.state()["batch"] is False


def test_the_master_sends_its_effective_batch_mode_to_the_fleet(build):
    _, engine, root, _ = build(batch=True, role="master")
    sent = []
    engine.fleet.propagate = lambda model_id, total, batch=False: sent.append((model_id, batch))
    model(root / "qwen")
    engine.load("qwen")
    assert engine.wait_loaded(TIMEOUT)
    assert sent == [("qwen", True)]


def test_cluster_load_takes_the_batch_mode_sent_by_the_master(build):
    base, engine, root, calls = build(cluster_secret=SECRET)
    folder = model(root / "qwen")
    status, body = signed_post(base, "/cluster/load", {"id": "qwen", "batch": True}, SECRET)
    assert status == 202, body
    assert engine.wait_loaded(TIMEOUT)
    assert calls.batch == [str(folder.resolve())] and engine.runner.batch is True

    status, body = signed_post(base, "/cluster/load", {"id": "qwen"}, SECRET)
    assert status == 202, body
    assert engine.wait_loaded(TIMEOUT)
    assert calls.runner == [str(folder.resolve())] and engine.runner.batch is False

    status, body = signed_post(base, "/cluster/load", {"id": "qwen", "batch": "oui"}, SECRET)
    assert (status, body["error"]["type"]) == (400, "invalid_request_error")


def test_the_server_queue_is_larger_than_the_library_default():
    assert _Server.request_queue_size == 512
