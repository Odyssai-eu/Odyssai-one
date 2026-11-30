"""Registre des replicas : unitaires sur `Registry` (pairs, secret et `fetch` injectes), puis bout en bout.

Les unitaires n'ouvrent aucun reseau. Le bout en bout relie deux vrais serveurs sur 127.0.0.1
(fixture `node` de conftest) et un faux `dns-sd` pour l'annonce.
Aucun test ne contacte Internet. Attentes par boucles bornees.
"""

import json
import os
import shlex
import signal
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import one.server as server
import pytest
from one.app import Engine
from one.cluster_auth import signed_request
from one.config import Config
from one.discovery import cluster_tag
from one.replicas import POLL_THREAD_NAME, Registry
from one.supervisor import Runner

HERE = Path(__file__).resolve().parent
FAKE_DNS = HERE / "fake_dns_sd.py"
FAKE_RUNNER = HERE / "fake_runner.py"
SERVICE = "_odyssai-one._tcp"
TIMEOUT = 5
SECRET = "a1" * 32
OTHER = "c3" * 32
KEY = "cle-de-test-0123456789"
TAG = cluster_tag(SECRET)


# --- helpers -----------------------------------------------------------------------------------------


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} non atteint en {TIMEOUT} s")


def peer(name: str, role: str = "replica", cluster: str = TAG, port: int = 48686) -> dict:
    return {
        "name": name,
        "host": f"{name.lower()}.local",
        "port": port,
        "txt": {"role": role, "cluster": cluster},
    }


class Fleet:
    """Pairs Bonjour et reponses scriptees. `replies[nom]` : dict (reponse) ou exception levee."""

    def __init__(self, peers: list[dict] | None = None):
        self.peers_list = list(peers or [])
        self.secret: str | None = SECRET
        self.replies: dict[str, object] = {}
        self.calls: list[str] = []

    def fetch(self, pair: dict, secret: str) -> dict:
        self.calls.append(pair["name"])
        reply = self.replies.get(pair["name"])
        if isinstance(reply, Exception):
            raise reply
        if reply is None:
            raise OSError("injoignable")
        return reply


def state(runner: str = "ready", model: str = "m1") -> dict:
    return {
        "runner": runner,
        "model": model,
        "queue": 0,
        "tps": 12.5,
        "free_disk_bytes": 10**9,
        "ram_bytes": 2 * 10**9,
        "version": "0.1.0",  # champ non recopie
    }


def registry_for(fleet: Fleet, **kwargs) -> Registry:
    return Registry(
        peers=lambda: fleet.peers_list,
        secret=lambda: fleet.secret,
        fetch=fleet.fetch,
        **kwargs,
    )


def names(registry: Registry) -> list[str]:
    return [entry["name"] for entry in registry.list()]


def status_of(registry: Registry, name: str) -> str | None:
    entry = registry.get(name)
    return None if entry is None else entry["status"]


# --- unitaires : pairs ignores ---------------------------------------------------------------------


def test_peer_of_another_cluster_is_ignored():
    fleet = Fleet([peer("Autre", cluster="ffffffff")])
    fleet.replies["Autre"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    assert registry.list() == []
    assert fleet.calls == []


def test_peer_without_cluster_tag_is_ignored():
    fleet = Fleet([{"name": "Nu", "host": "nu.local", "port": 1, "txt": {"role": "replica"}}])
    fleet.replies["Nu"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    assert registry.list() == [] and fleet.calls == []


def test_master_peer_is_ignored():
    fleet = Fleet([peer("Maitre", role="master")])
    fleet.replies["Maitre"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    assert registry.list() == [] and fleet.calls == []


def test_without_secret_there_is_no_replica():
    fleet = Fleet([peer("R1")])
    fleet.secret = None
    fleet.replies["R1"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    assert registry.list() == [] and fleet.calls == []


# --- unitaires : etat et echecs -------------------------------------------------------------------


def test_success_copies_the_state_fields():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state(runner="ready", model="qwen")
    registry = registry_for(fleet)
    registry.poll_once()
    entry = registry.get("R1")
    assert entry["status"] == "ok"
    assert (entry["runner"], entry["model"], entry["queue"], entry["tps"]) == ("ready", "qwen", 0, 12.5)
    assert (entry["free_disk_bytes"], entry["ram_bytes"]) == (10**9, 2 * 10**9)
    assert (entry["host"], entry["port"]) == ("r1.local", 48686)
    assert "version" not in entry


def test_answered_then_failing_stays_ok_then_unreachable_at_the_third_failure():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state(runner="ready", model="qwen")
    registry = registry_for(fleet)
    registry.poll_once()
    fleet.replies["R1"] = OSError("coupé")
    registry.poll_once()
    registry.poll_once()
    kept = registry.get("R1")
    assert kept["status"] == "ok" and kept["runner"] == "ready" and kept["model"] == "qwen"
    registry.poll_once()
    assert registry.get("R1")["status"] == "unreachable"


def test_a_reply_brings_back_ok_and_resets_the_counter():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    fleet.replies["R1"] = OSError("coupé")
    for _ in range(3):
        registry.poll_once()
    assert status_of(registry, "R1") == "unreachable"
    fleet.replies["R1"] = state(runner="busy")
    registry.poll_once()
    assert registry.get("R1")["status"] == "ok"
    assert registry.get("R1")["runner"] == "busy"
    fleet.replies["R1"] = OSError("coupé")
    registry.poll_once()
    registry.poll_once()
    assert status_of(registry, "R1") == "ok"


def test_failed_probe_keeps_its_text_and_a_reply_clears_it():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    assert registry.get("R1")["probe_error"] is None
    fleet.replies["R1"] = OSError("coupé")
    registry.poll_once()
    entry = registry.get("R1")
    assert entry["probe_error"] == "coupé"
    assert entry["error"] is None  # `error` reste celui des phases de Fleet
    fleet.replies["R1"] = urllib.error.URLError(ConnectionRefusedError(111, "Connection refused"))
    registry.poll_once()
    assert registry.get("R1")["probe_error"] == "[Errno 111] Connection refused"
    fleet.replies["R1"] = state(runner="busy")
    registry.poll_once()
    assert registry.get("R1")["probe_error"] is None


def test_mute_probe_reports_the_timeout_then_a_reply_clears_it():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state()
    release = threading.Event()
    mute = threading.Event()

    def fetch(pair: dict, secret: str) -> dict:
        if mute.is_set():
            release.wait(TIMEOUT)
            raise OSError("trop tard")
        return fleet.fetch(pair, secret)

    registry = Registry(
        peers=lambda: fleet.peers_list, secret=lambda: fleet.secret, fetch=fetch, timeout_s=0.05
    )
    registry.poll_once()
    mute.set()
    try:
        registry.poll_once()
        assert registry.get("R1")["probe_error"] == "pas de reponse en 0.05 s"
    finally:
        release.set()
    mute.clear()
    registry.poll_once()
    assert registry.get("R1")["probe_error"] is None


def test_never_joined_replica_is_absent_then_unreachable_at_the_third_failure():
    fleet = Fleet([peer("Jamais")])
    registry = registry_for(fleet)
    registry.poll_once()
    registry.poll_once()
    assert registry.list() == [] and registry.get("Jamais") is None
    registry.poll_once()
    entry = registry.get("Jamais")
    assert entry["status"] == "unreachable"
    assert (entry["runner"], entry["model"], entry["queue"], entry["tps"]) == (None, None, None, None)
    assert (entry["free_disk_bytes"], entry["ram_bytes"]) == (None, None)


def test_replica_that_leaves_bonjour_is_removed():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    fleet.peers_list = []
    registry.poll_once()
    assert registry.list() == [] and registry.get("R1") is None


def test_changed_secret_empties_the_registry_on_the_next_round():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state()
    registry = registry_for(fleet)
    registry.poll_once()
    assert names(registry) == ["R1"]
    fleet.secret = OTHER
    registry.poll_once()
    assert registry.list() == []


def test_a_mute_replica_does_not_delay_the_others_beyond_the_timeout():
    fleet = Fleet([peer("Rapide"), peer("Muet")])
    fleet.replies["Rapide"] = state()
    release = threading.Event()

    def fetch(pair: dict, secret: str) -> dict:
        if pair["name"] == "Muet":
            release.wait(3.0)
            raise OSError("trop tard")
        return fleet.fetch(pair, secret)

    registry = Registry(
        peers=lambda: fleet.peers_list, secret=lambda: fleet.secret, timeout_s=0.5, fetch=fetch
    )
    try:
        started = time.monotonic()
        registry.poll_once()
        elapsed = time.monotonic() - started
    finally:
        release.set()
    assert elapsed < 1.5, f"poll_once a pris {elapsed:.2f} s"
    assert registry.get("Rapide")["status"] == "ok"
    assert registry.get("Muet") is None


# --- unitaires : boucle de sondage ----------------------------------------------------------------------


def test_loop_polls_several_rounds_and_stop_returns_fast():
    fleet = Fleet([peer("R1")])
    fleet.replies["R1"] = state()
    registry = registry_for(fleet, interval_s=0.05)
    registry.start()
    try:
        wait_until(lambda: len(fleet.calls) >= 3, "trois tours de sondage")
    finally:
        started = time.monotonic()
        registry.stop()
    assert time.monotonic() - started < 1.0
    assert not registry.running


def test_double_start_runs_one_thread():
    registry = registry_for(Fleet(), interval_s=0.05)
    registry.start()
    registry.start()
    try:
        alive = [t for t in threading.enumerate() if t.name == POLL_THREAD_NAME and t.is_alive()]
        assert len(alive) == 1
    finally:
        registry.stop()


def test_exception_in_peers_does_not_kill_the_loop():
    fleet = Fleet()
    calls = {"n": 0}

    def flaky_peers() -> list[dict]:
        calls["n"] += 1
        if calls["n"] <= 2:
            raise RuntimeError("découverte cassée")
        return [peer("R1")]

    fleet.replies["R1"] = state()
    registry = Registry(peers=flaky_peers, secret=lambda: fleet.secret, interval_s=0.05, fetch=fleet.fetch)
    registry.start()
    try:
        wait_until(lambda: len(fleet.calls) >= 1, "un tour apres les exceptions")
        assert registry.running
    finally:
        registry.stop()


def test_stop_without_start_is_harmless():
    registry = registry_for(Fleet())
    registry.stop()
    assert not registry.running


# --- bout en bout : deux serveurs appaires --------------------------------------------------------------


def send(req: urllib.request.Request) -> tuple[int, str]:
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, resp.read().decode("utf-8")
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode("utf-8")


def get(base: str, path: str) -> tuple[int, str]:
    return send(urllib.request.Request(base + path))


def get_json(base: str, path: str) -> dict:
    status, raw = get(base, path)
    assert status == 200, raw
    return json.loads(raw)


def signed_get(base: str, path: str, secret: str) -> tuple[int, str]:
    return send(signed_request(secret, "GET", base + path))


def post_json(base: str, path: str, payload: dict) -> tuple[int, str]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    return send(req)


def fake_runner_factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE_RUNNER), mode], {"MLX_WORLD_SIZE": "1"})


def make_model(root: Path, name: str) -> str:
    folder = root / name
    folder.mkdir()
    (folder / "mode.txt").write_text("gen", encoding="utf-8")
    return str(folder)


def point_master_at(master: Engine, replica_base: str) -> None:
    """Le master voit un seul pair Bonjour : le replica de test, sur le bon port et le bon tag."""
    port = urlsplit(replica_base).port
    pair = {"name": "Replica", "host": "127.0.0.1", "port": port, "txt": {"role": "replica", "cluster": TAG}}
    master.peers = lambda: [pair]


def replicas_on(base: str) -> list[dict]:
    return get_json(base, "/admin/replicas")["replicas"]


def test_cluster_state_is_signed_and_has_disk_and_ram_but_no_secret(node):
    _, base = node("replica", cluster_secret=SECRET, api_key=KEY)
    assert get(base, "/cluster/state")[0] == 401
    status, raw = signed_get(base, "/cluster/state", SECRET)
    assert status == 200
    body = json.loads(raw)
    admin = get_json(base, "/admin/state")
    assert set(admin) <= set(body)
    for field in ("free_disk_bytes", "ram_bytes"):
        assert isinstance(body[field], int) and not isinstance(body[field], bool) and body[field] > 0
    assert SECRET not in raw and KEY not in raw


def test_master_polls_its_replica_and_sees_the_loaded_model(node, tmp_path):
    master, mbase = node("master", role="master", cluster_secret=SECRET)
    replica, rbase = node(
        "replica", role="replica", cluster_secret=SECRET, runner_factory=fake_runner_factory
    )
    point_master_at(master, rbase)
    master.replicas.poll_once()
    seen = replicas_on(mbase)
    assert [(r["name"], r["status"], r["runner"]) for r in seen] == [("Replica", "ok", "absent")]

    replica.load(make_model(tmp_path, "m1"))
    assert replica.wait_loaded(TIMEOUT)
    master.replicas.poll_once()
    seen = replicas_on(mbase)
    assert seen[0]["runner"] == "ready"
    assert seen[0]["model"]


def test_replica_that_stops_answering_becomes_unreachable_after_three_polls(node):
    master, mbase = node("master", role="master", cluster_secret=SECRET)
    _, rbase = node("replica", role="replica", cluster_secret=SECRET)
    point_master_at(master, rbase)
    master.replicas.poll_once()
    assert replicas_on(mbase)[0]["status"] == "ok"
    node.stop(rbase)
    for _ in range(3):
        master.replicas.poll_once()
    assert replicas_on(mbase)[0]["status"] == "unreachable"


def test_role_route_switches_persists_and_is_loopback_only(node, monkeypatch):
    master, mbase = node("master", role="master")
    assert post_json(mbase, "/admin/role", {"role": "replica"}) == (200, json.dumps({"role": "replica"}))
    assert replicas_on(mbase) == []
    assert master.config.role == "replica"
    saved = json.loads(master.config_path.read_text(encoding="utf-8"))
    assert saved["role"] == "replica"
    assert post_json(mbase, "/admin/role", {"role": "bogus"})[0] == 400
    assert post_json(mbase, "/admin/role", {})[0] == 400
    assert master.config.role == "replica"

    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    assert post_json(mbase, "/admin/role", {"role": "master"})[0] == 403
    assert get(mbase, "/admin/replicas")[0] == 403


# --- bout en bout : annonce et sondage suivent le role (faux dns-sd) --------------------------------------


def alive_pids(state_dir: Path) -> list[int]:
    folder = state_dir / "pids"
    if not folder.exists():
        return []
    alive = []
    for entry in folder.iterdir():
        try:
            os.kill(int(entry.name.partition("-")[2]), 0)
        except ProcessLookupError:
            continue
        alive.append(int(entry.name.partition("-")[2]))
    return alive


def announced(state_dir: Path) -> list[str]:
    try:
        return json.loads((state_dir / "announce.json").read_text(encoding="utf-8"))["args"]
    except (OSError, ValueError, KeyError):
        return []


@pytest.fixture
def fake_dns(tmp_path, monkeypatch):
    state_dir = tmp_path / "dns-state"
    state_dir.mkdir()
    monkeypatch.setenv("FAKE_DNS_SD_DIR", str(state_dir))
    launcher = tmp_path / "dns-sd"
    launcher.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE_DNS))} "$@"\n', encoding="utf-8"
    )
    launcher.chmod(0o755)
    yield str(launcher), state_dir
    for pid in alive_pids(state_dir):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def test_set_role_reannounces_and_starts_or_stops_polling(fake_dns, serve, tmp_path):
    launcher, state_dir = fake_dns
    engine = Engine(
        Config(mode="replica", role="replica", models_dir=tmp_path / "models"),
        dns_sd=launcher,
        node_name="Moi",
        replica_interval_s=0.05,
    )
    serve(engine)
    engine.start_discovery()
    try:
        wait_until(lambda: "role=replica" in announced(state_dir), "annonce en replica")
        assert not engine.replicas.running

        engine.set_role("master")
        wait_until(lambda: "role=master" in announced(state_dir), "annonce en master")
        wait_until(lambda: engine.replicas.running, "sondage lance en master")

        engine.set_role("replica")
        assert not engine.replicas.running
        assert engine.replicas.list() == []
        wait_until(lambda: "role=replica" in announced(state_dir), "annonce revenue en replica")

        engine.set_role("master")
        wait_until(lambda: engine.replicas.running, "sondage relance en master")
    finally:
        engine.shutdown()
    assert not engine.replicas.running
    assert not any(t.name == POLL_THREAD_NAME and t.is_alive() for t in threading.enumerate())
    assert alive_pids(state_dir) == []


def test_set_role_rejects_unknown_roles(tmp_path):
    engine = Engine(Config(mode="normal", models_dir=tmp_path / "models"))
    with pytest.raises(ValueError):
        engine.set_role("chef")
    assert engine.config.role == "replica"
