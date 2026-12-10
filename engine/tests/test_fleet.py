"""Flotte : le master pousse son modele charge vers ses replicas (synchronisation, puis chargement).

Unitaires sur `Fleet` avec un transport injecte (aucun reseau) et des delais minuscules. Bout en bout : deux
vrais serveurs sur 127.0.0.1 (fixture `node` de conftest), faux runner. Attentes par boucles bornees ; chaque
requete de test a un delai de 5 s. Aucun test ne contacte Internet.
"""

import collections
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one.cluster_auth import signed_request
from one.discovery import cluster_tag
from one.replicas import FLEET_THREAD_PREFIX, RETRY_BASE_S, RETRY_MAX_S, Fleet, Registry
from one.supervisor import Runner

HERE = Path(__file__).resolve().parent
FAKE_RUNNER = HERE / "fake_runner.py"
TIMEOUT = 5
LOOP_S = 15
SECRET = "a1" * 32
TAG = cluster_tag(SECRET)
MASTER_PORT = 8000
MODEL = "acme/Fleet"
OLD, NEW = "acme/Old", "acme/New"
TOTAL = 100
MODEL_FILES = {
    "config.json": b'{"model_type": "demo"}',
    "model.safetensors": bytes(range(256)) * 4,
    "mode.txt": b"gen",
}

DONE = {"state": "done", "bytes_done": TOTAL, "bytes_total": TOTAL, "error": None}
RUNNING = {"state": "running", "bytes_done": 10, "bytes_total": TOTAL, "error": None}


def progress(done: int) -> dict:
    return {"state": "running", "bytes_done": done, "bytes_total": TOTAL, "error": None}


def failed(message: str) -> dict:
    return {"state": "error", "bytes_done": 0, "bytes_total": TOTAL, "error": message}


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + LOOP_S
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} non atteint en {LOOP_S} s")


def fleet_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name.startswith(FLEET_THREAD_PREFIX) and t.is_alive()]


# --- transport scripte : replicas sans reseau -------------------------------------------------------

Call = collections.namedtuple("Call", "name method path body model")


def _take(seq: list):
    """Consomme la premiere reponse de `seq` ; la derniere se repete. Une exception est levee."""
    item = seq.pop(0) if len(seq) > 1 else seq[0]
    if isinstance(item, BaseException):
        raise item
    return item


class FakeNode:
    """Un replica scripte. `sync[modele]` : reponses de GET /cluster/sync ; `runner` : reponses de GET
    /cluster/state pendant le chargement (None : pret, sur le modele envoye). `registry_state` : ce que voit
    le sondage du registre."""

    def __init__(self, name: str, ram: int, sync: dict | None):
        self.name = name
        self.sync = {key: list(value) for key, value in (sync or {}).items()}
        self.sync_post = (202, {"state": "running"})
        self.load_post = (202, {"status": "loading"})
        self.runner: list | None = None
        self.unload_post = (200, {"status": "absent"})
        self.registry_state = {
            "runner": "absent",
            "model": None,
            "queue": 0,
            "tps": None,
            "free_disk_bytes": 10**9,
            "ram_bytes": ram,
        }
        self.delay = 0.0
        self.down = False
        self.current: str | None = None
        # Mode lot du dernier `/cluster/load` recu, rendu dans l'etat comme un vrai replica.
        self.batch = False

    def next_sync(self) -> dict:
        return _take(self.sync.get(self.current, [dict(DONE)]))

    def next_state(self) -> dict:
        if self.runner is None:
            return {"runner": "ready", "model": self.current, "batch": self.batch, "error": None}
        return _take(self.runner)


class FakeNet:
    """Transport `call(peer, method, path, body)` et sondage du registre, pour des replicas scriptes."""

    def __init__(self):
        self.nodes: dict[str, FakeNode] = {}
        self.peers_list: list[dict] = []
        self.calls: list[Call] = []
        self.spy: list[tuple] = []  # (nom, phase, octets) vus par le replica a chaque sondage de sync
        self.registry: Registry | None = None
        self._lock = threading.Lock()

    def add(self, name: str, *, ram: int = 2 * 10**9, sync: dict | None = None) -> FakeNode:
        self.nodes[name] = FakeNode(name, ram, sync)
        self.peers_list.append(self.peer(name))
        return self.nodes[name]

    @staticmethod
    def peer(name: str) -> dict:
        return {
            "name": name,
            "host": f"{name.lower()}.local",
            "port": 48686,
            "txt": {"role": "replica", "cluster": TAG},
        }

    def registry_fetch(self, peer: dict) -> dict:
        node = self.nodes[peer["name"]]
        if node.down:
            raise OSError("injoignable")
        return dict(node.registry_state)

    def __call__(self, peer: dict, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        node = self.nodes[peer["name"]]
        if method == "POST" and path == "/cluster/sync":
            node.current = body["id"]
        with self._lock:
            self.calls.append(Call(node.name, method, path, body, node.current))
        if node.down:
            raise OSError("injoignable")
        if node.delay:
            time.sleep(node.delay)
        if method == "POST" and path == "/cluster/sync":
            return node.sync_post
        if method == "GET" and path == "/cluster/sync":
            if self.registry is not None and self.registry.get(node.name) is not None:
                view = self.registry.get(node.name)
                self.spy.append((node.name, view["phase"], view["bytes_done"]))
            return 200, node.next_sync()
        if method == "POST" and path == "/cluster/load":
            node.batch = bool((body or {}).get("batch", False))
            return node.load_post
        if method == "GET" and path == "/cluster/state":
            return 200, node.next_state()
        if method == "POST" and path == "/cluster/unload":
            return node.unload_post
        raise AssertionError(f"route inattendue : {method} {path}")


def steps_of(net: FakeNet, name: str) -> list[tuple[str, str]]:
    return [(c.method, c.path) for c in net.calls if c.name == name]


def count(net: FakeNet, name: str, method: str, path: str) -> int:
    return sum(1 for c in net.calls if c.name == name and (c.method, c.path) == (method, path))


def phase_of(registry: Registry, name: str) -> str | None:
    view = registry.get(name)
    return None if view is None else view["phase"]


def error_of(registry: Registry, name: str) -> str | None:
    view = registry.get(name)
    return None if view is None else view["error"]


@pytest.fixture
def fleet_env():
    made: list[Fleet] = []

    def make(*, sync_poll_s: float = 0.01, load_timeout_s: float = 5.0, timeout_s: float = 5.0, clock=None):
        net = FakeNet()
        registry = Registry(
            peers=lambda: net.peers_list,
            secret=lambda: SECRET,
            fetch=lambda peer, key: net.registry_fetch(peer),
            on_round=lambda: fleet.reconcile(),
        )
        fleet = Fleet(
            registry,
            secret=lambda: SECRET,
            master_port=lambda: MASTER_PORT,
            call=net,
            sync_poll_s=sync_poll_s,
            load_timeout_s=load_timeout_s,
            timeout_s=timeout_s,
            **({"clock": clock} if clock is not None else {}),
        )
        net.registry = registry
        made.append(fleet)
        return net, registry, fleet

    yield make
    for fleet in made:
        fleet.stop()


# --- unitaires : sequence nominale et erreurs d'une sequence ---------------------------------------


def test_nominal_sequence_syncs_then_loads_then_is_ready(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", sync={MODEL: [progress(40), progress(80), dict(DONE)]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret")

    calls = [c for c in net.calls if c.name == "R1"]
    assert calls[0].method == "POST" and calls[0].path == "/cluster/sync"
    assert calls[0].body == {"id": MODEL, "port": MASTER_PORT}
    without_state = [(c.method, c.path) for c in calls if c.path != "/cluster/state"]
    assert without_state == [("POST", "/cluster/sync")] + [("GET", "/cluster/sync")] * 3 + [
        ("POST", "/cluster/load")
    ]
    assert [c.body for c in calls if c.path == "/cluster/load"] == [{"id": MODEL, "batch": False}]
    assert (calls[-1].method, calls[-1].path) == ("GET", "/cluster/state")
    assert ("R1", "syncing", 40) in net.spy and ("R1", "syncing", 80) in net.spy
    assert error_of(registry, "R1") is None


def test_a_verifying_replica_is_in_phase_syncing(fleet_env):
    net, registry, fleet = fleet_env()
    verifying = {"state": "verifying", "bytes_done": 0, "bytes_total": TOTAL, "error": None}
    net.add("R1", sync={MODEL: [verifying, verifying, progress(40), dict(DONE)]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret")
    assert error_of(registry, "R1") is None
    polls = [phase for name, phase, _ in net.spy if name == "R1"]
    assert len(polls) >= 3 and set(polls) == {"syncing"}
    assert ("R1", "syncing", 0) in net.spy


def test_two_sync_failures_are_tolerated(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", sync={MODEL: [OSError("coupé"), OSError("coupé"), dict(DONE)]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret malgre deux coupures")


def test_model_too_large_for_the_replica_sends_nothing(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", ram=1000)
    registry.poll_once()
    fleet.propagate(MODEL, 10**6)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "model_too_large"
    assert steps_of(net, "R1") == []


def test_sync_error_on_the_replica_keeps_its_message(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", sync={MODEL: [progress(10), failed("disque plein")]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "disque plein"
    assert count(net, "R1", "POST", "/cluster/load") == 0


def test_three_failed_sync_polls_mean_unreachable(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", sync={MODEL: [OSError("a"), OSError("b"), OSError("c")]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "unreachable"
    assert count(net, "R1", "POST", "/cluster/load") == 0


def test_refused_load_gives_its_error_type(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1").load_post = (422, {"error": {"type": "model_too_large", "message": "trop gros"}})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "model_too_large"


def test_runner_error_after_load_keeps_the_runner_message(fleet_env):
    net, registry, fleet = fleet_env()
    node = net.add("R1")
    node.runner = [
        {"runner": "loading", "model": MODEL, "error": None},
        {"runner": "error", "model": MODEL, "error": "boum"},
    ]
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "boum"


def test_load_that_never_finishes_times_out(fleet_env):
    net, registry, fleet = fleet_env(load_timeout_s=0.2)
    net.add("R1").runner = [{"runner": "loading", "model": MODEL, "error": None}]
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "load_timeout"


# --- unitaires : parallelisme, annulation, arret ---------------------------------------------------


def test_two_replicas_in_parallel_one_failing_does_not_stop_the_other(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("A")
    net.add("B").sync_post = (502, {"error": {"type": "sync_failed", "message": "x"}})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "A") == "ready", "A pret")
    assert phase_of(registry, "B") == "error"
    assert error_of(registry, "B") == "sync_failed"


def test_a_slow_replica_does_not_delay_the_other(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("Rapide")
    net.add("Lent").delay = 0.5
    registry.poll_once()
    started = time.monotonic()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "Rapide") == "ready", "Rapide pret")
    elapsed = time.monotonic() - started
    assert elapsed < 0.4, f"le replica rapide a attendu {elapsed:.2f} s"
    assert phase_of(registry, "Lent") != "ready"


def test_a_new_request_cancels_the_running_sequence(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", sync={OLD: [dict(RUNNING)], NEW: [dict(DONE)]})
    registry.poll_once()
    fleet.propagate(OLD, TOTAL)
    wait_until(
        lambda: (
            sum(1 for c in net.calls if c.model == OLD and c.path == "/cluster/sync" and c.method == "GET")
            >= 2
        ),
        "ancienne sequence en cours",
    )
    fleet.propagate(NEW, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "ready", "nouvelle sequence prete")

    old_index = [i for i, c in enumerate(net.calls) if c.model == OLD]
    new_index = [i for i, c in enumerate(net.calls) if c.model == NEW]
    assert old_index and new_index
    # L'ancienne s'arrete avant que la nouvelle ne parle au replica : plus aucun appel pour elle apres.
    assert max(old_index) < min(new_index)
    assert count(net, "R1", "POST", "/cluster/load") == 1
    assert [c.body for c in net.calls if c.path == "/cluster/load"] == [{"id": NEW, "batch": False}]


def test_unload_all_cancels_sequences_and_unloads_every_ok_replica(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("A")
    net.add("B", sync={MODEL: [dict(RUNNING)]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(
        lambda: phase_of(registry, "A") == "ready" and phase_of(registry, "B") == "syncing",
        "A pret et B en cours",
    )
    fleet.unload_all()
    assert phase_of(registry, "A") == "idle" and phase_of(registry, "B") == "idle"
    assert sorted({c.name for c in net.calls if c.path == "/cluster/unload"}) == ["A", "B"]
    assert [t for t in fleet_threads() if t.name == f"{FLEET_THREAD_PREFIX}B"] == []


def test_a_replica_that_appears_while_a_model_is_wanted_gets_it(fleet_env):
    net, registry, fleet = fleet_env()
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    net.add("R1")
    registry.poll_once()
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret apres son apparition")


def test_the_batch_mode_of_the_master_is_sent_to_each_replica(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1")
    net.add("R2")
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL, batch=True)
    wait_until(
        lambda: phase_of(registry, "R1") == "ready" and phase_of(registry, "R2") == "ready",
        "R1 et R2 prets en lot",
    )
    loads = [c for c in net.calls if c.path == "/cluster/load"]
    assert sorted(c.name for c in loads) == ["R1", "R2"]
    assert all(c.body == {"id": MODEL, "batch": True} for c in loads)


def test_a_replica_that_appears_later_gets_the_batch_mode_wanted(fleet_env):
    net, registry, fleet = fleet_env()
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL, batch=True)
    net.add("R1")
    registry.poll_once()
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret apres son apparition")
    assert [c.body for c in net.calls if c.path == "/cluster/load"] == [{"id": MODEL, "batch": True}]


def test_an_error_replica_is_not_relaunched_but_a_reappearing_one_is(fleet_env):
    net, registry, fleet = fleet_env()
    node = net.add("R1", sync={MODEL: [failed("disque plein")]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    for _ in range(3):
        registry.poll_once()
    assert count(net, "R1", "POST", "/cluster/sync") == 1

    net.peers_list.clear()
    registry.poll_once()
    assert registry.get("R1") is None
    node.sync[MODEL] = [dict(DONE)]
    net.peers_list.append(net.peer("R1"))
    registry.poll_once()
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret apres sa reapparition")
    assert count(net, "R1", "POST", "/cluster/sync") == 2


def test_an_unreachable_replica_is_relaunched_once_it_answers_again(fleet_env):
    now = [100.0]
    net, registry, fleet = fleet_env(clock=lambda: now[0])
    node = net.add("R1")
    registry.poll_once()
    node.down = True
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "unreachable"
    node.down = False
    # L'attente est armee au premier tour, pas ecoulee : rien ne repart.
    registry.poll_once()
    registry.poll_once()
    assert phase_of(registry, "R1") == "error"
    assert count(net, "R1", "POST", "/cluster/sync") == 1
    now[0] += RETRY_BASE_S
    registry.poll_once()
    registry.poll_once()
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret sans intervention")
    assert count(net, "R1", "POST", "/cluster/sync") == 2


def test_a_busy_replica_is_relaunched_once_it_is_free(fleet_env):
    # Un replica qui redemarre recharge seul son modele : il repond 409 `busy` au chargement du master.
    now = [100.0]
    net, registry, fleet = fleet_env(clock=lambda: now[0])
    node = net.add("R1")
    node.load_post = (409, {"error": {"type": "busy", "message": "un chargement est deja en cours"}})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "busy"
    node.load_post = (202, {"status": "loading"})
    registry.poll_once()  # arme l'attente
    now[0] += RETRY_BASE_S
    registry.poll_once()  # attente ecoulee : retour a `idle`
    registry.poll_once()  # `idle` : la sequence repart
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret sans intervention")
    assert count(net, "R1", "POST", "/cluster/load") == 2


def test_the_wait_before_a_relaunch_doubles_after_each_failure_in_a_row(fleet_env):
    now = [100.0]
    net, registry, fleet = fleet_env(clock=lambda: now[0])
    node = net.add("R1")
    node.sync_post = (502, {"error": {"type": "sync_failed", "message": "master injoignable"}})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "error", "R1 en erreur")
    assert error_of(registry, "R1") == "sync_failed"
    for attendu, attente in ((2, RETRY_BASE_S), (3, 2 * RETRY_BASE_S)):
        registry.poll_once()  # arme l'attente
        now[0] += attente - 0.1
        registry.poll_once()
        assert count(net, "R1", "POST", "/cluster/sync") == attendu - 1
        now[0] += 0.1
        registry.poll_once()  # attente ecoulee : retour a `idle`
        registry.poll_once()  # `idle` : la sequence repart
        wait_until(lambda n=attendu: count(net, "R1", "POST", "/cluster/sync") == n, "relance")
        wait_until(lambda: phase_of(registry, "R1") == "error", "R1 de nouveau en erreur")
    node.sync_post = (202, {"state": "running"})
    registry.poll_once()
    now[0] += RETRY_MAX_S
    registry.poll_once()
    registry.poll_once()
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret")


def test_a_ready_replica_that_loses_its_model_is_idle_then_resynced(fleet_env):
    net, registry, fleet = fleet_env()
    node = net.add("R1")
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret")
    node.registry_state = {**node.registry_state, "runner": "ready", "model": MODEL}
    registry.poll_once()
    assert phase_of(registry, "R1") == "ready"

    node.registry_state = {**node.registry_state, "runner": "absent", "model": None}
    registry.poll_once()
    assert phase_of(registry, "R1") == "idle"
    assert count(net, "R1", "POST", "/cluster/sync") == 1

    registry.poll_once()
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 resynchronise")
    assert count(net, "R1", "POST", "/cluster/sync") == 2


def test_a_poll_older_than_the_ready_phase_does_not_reload_the_replica(fleet_env):
    """Un sondage parti avant le passage a `ready` montre encore `absent` : il ne doit rien relancer."""
    net, registry, fleet = fleet_env()
    net.add("R1")
    registry.poll_once()  # etat sonde : runner absent
    fleet.propagate(MODEL, TOTAL)
    wait_until(lambda: phase_of(registry, "R1") == "ready", "R1 pret")
    assert not registry.state_is_fresh("R1")  # l'etat connu date d'avant `ready`

    fleet.reconcile()
    assert phase_of(registry, "R1") == "ready"
    assert count(net, "R1", "POST", "/cluster/sync") == 1


def test_refusing_a_model_puts_ok_replicas_in_error_and_wants_nothing(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1")
    registry.poll_once()
    fleet.refuse("model_not_shareable")
    assert phase_of(registry, "R1") == "error"
    assert error_of(registry, "R1") == "model_not_shareable"
    registry.poll_once()
    assert steps_of(net, "R1") == []


def test_stop_leaves_no_fleet_thread(fleet_env):
    net, registry, fleet = fleet_env()
    net.add("R1", sync={MODEL: [dict(RUNNING)]})
    net.add("R2", sync={MODEL: [dict(RUNNING)]})
    registry.poll_once()
    fleet.propagate(MODEL, TOTAL)
    wait_until(
        lambda: phase_of(registry, "R1") == "syncing" and phase_of(registry, "R2") == "syncing", "en cours"
    )
    fleet.stop()
    assert fleet_threads() == []
    assert phase_of(registry, "R1") == "idle" and phase_of(registry, "R2") == "idle"


# --- bout en bout : deux serveurs appaires ---------------------------------------------------------


def send(req: urllib.request.Request) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def get_json(base: str, path: str) -> dict:
    status, body = send(urllib.request.Request(base + path))
    assert status == 200, body
    return body


def post_json(base: str, path: str, payload: dict) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8")
    return send(
        urllib.request.Request(
            base + path, data=data, method="POST", headers={"Content-Type": "application/json"}
        )
    )


def signed_post(base: str, path: str, payload: dict | None, secret: str | None) -> tuple[int, dict]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    url = base + path
    if secret is None:
        request = urllib.request.Request(url, data=body, method="POST")
    else:
        request = signed_request(secret, "POST", url, body)
    return send(request)


def fake_runner_factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE_RUNNER), mode], {"MLX_WORLD_SIZE": "1"})


def put_model(models_dir: Path, model_id: str, files: dict[str, bytes]) -> Path:
    folder = models_dir / model_id
    for rel, data in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return folder


def replica_view(master, mbase: str) -> dict | None:
    """Le replica tel que le master le voit, apres un tour de sondage (le sondage de test est manuel)."""
    master.replicas.poll_once()
    replicas = get_json(mbase, "/admin/replicas")["replicas"]
    return replicas[0] if replicas else None


@pytest.fixture
def pair(node):
    """Un master et un replica appaires ; le master ne voit que ce replica. Sondage de flotte rapide."""
    master, mbase = node("master", role="master", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    replica, rbase = node(
        "replica", role="replica", cluster_secret=SECRET, runner_factory=fake_runner_factory
    )
    # Le mode `replica` est celui ou la flotte est active (la decouverte, elle, ne tourne pas dans ces tests).
    master.config.mode = "replica"
    replica.config.mode = "replica"
    master.fleet.sync_poll_s = 0.02
    pair_entry = {
        "name": "Replica",
        "host": "127.0.0.1",
        "port": urlsplit(rbase).port,
        "txt": {"role": "replica", "cluster": TAG},
    }
    master.peers = lambda: [pair_entry]
    yield master, mbase, replica, rbase
    master.shutdown()
    replica.shutdown()


def bring_up(master, mbase: str, replica, rbase: str) -> None:
    """Charge MODEL sur le master, et attend que le master et le replica soient prets."""
    put_model(master.config.models_dir, MODEL, MODEL_FILES)
    status, body = post_json(mbase, "/admin/load", {"model": MODEL})
    assert status == 202, body
    wait_until(lambda: get_json(mbase, "/admin/state")["runner"] == "ready", "master charge")
    wait_until(lambda: (replica_view(master, mbase) or {}).get("phase") == "ready", "replica pret")


def test_load_on_the_master_reaches_the_replica(pair):
    master, mbase, replica, rbase = pair
    bring_up(master, mbase, replica, rbase)
    seen = replica_view(master, mbase)
    assert seen["status"] == "ok" and seen["phase"] == "ready" and seen["error"] is None
    assert seen["bytes_total"] > 0
    assert MODEL in [item["id"] for item in get_json(rbase, "/admin/models/local")["models"]]
    state = get_json(rbase, "/admin/state")
    assert state["runner"] == "ready" and state["model"] == MODEL


def test_unload_on_the_master_unloads_the_replica(pair):
    master, mbase, replica, rbase = pair
    bring_up(master, mbase, replica, rbase)
    status, body = post_json(mbase, "/admin/unload", {})
    assert status == 200, body
    wait_until(lambda: get_json(rbase, "/admin/state")["runner"] == "absent", "replica decharge")
    wait_until(lambda: (replica_view(master, mbase) or {}).get("phase") == "idle", "replica idle")


def test_model_from_outside_models_dir_is_refused_by_the_replica(pair, tmp_path):
    master, mbase, replica, rbase = pair
    outside = put_model(tmp_path / "ailleurs", "Outside", MODEL_FILES)
    master.replicas.poll_once()
    status, body = post_json(mbase, "/admin/load", {"model": str(outside)})
    assert status == 202, body
    wait_until(lambda: get_json(mbase, "/admin/state")["runner"] == "ready", "master charge")
    wait_until(
        lambda: (replica_view(master, mbase) or {}).get("error") == "model_not_shareable",
        "replica refuse le modele",
    )
    assert (replica_view(master, mbase) or {}).get("phase") == "error"
    assert replica.puller.state()["id"] is None
    assert replica.downloads.list() == []


def test_failed_master_load_sends_nothing_to_the_replica(pair):
    master, mbase, replica, rbase = pair
    put_model(master.config.models_dir, MODEL, {**MODEL_FILES, "mode.txt": b"die"})
    master.replicas.poll_once()
    status, body = post_json(mbase, "/admin/load", {"model": MODEL})
    assert status == 202, body
    wait_until(lambda: get_json(mbase, "/admin/state")["error"] is not None, "chargement en echec")
    assert (replica_view(master, mbase) or {}).get("phase") == "idle"
    assert replica.puller.state()["id"] is None
    assert replica.downloads.list() == []


def test_cluster_load_and_unload_are_signed_and_replica_only(pair):
    master, mbase, replica, rbase = pair
    put_model(replica.config.models_dir, MODEL, MODEL_FILES)
    assert signed_post(rbase, "/cluster/load", {"id": MODEL}, None)[0] == 401
    assert signed_post(rbase, "/cluster/unload", {}, None)[0] == 401
    status, body = signed_post(mbase, "/cluster/load", {"id": MODEL}, SECRET)
    assert (status, body["error"]["type"]) == (409, "not_replica")
    status, body = signed_post(mbase, "/cluster/unload", {}, SECRET)
    assert (status, body["error"]["type"]) == (409, "not_replica")
    status, body = signed_post(rbase, "/cluster/load", {"id": "inconnu/Modele"}, SECRET)
    assert status == 400, body


def test_a_replica_role_or_normal_mode_load_starts_no_fleet_thread(node, tmp_path):
    solo, sbase = node("solo", role="replica", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    lonely, lbase = node("lonely", role="master", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    try:
        for engine, base in ((solo, sbase), (lonely, lbase)):
            put_model(engine.config.models_dir, MODEL, MODEL_FILES)
            status, body = post_json(base, "/admin/load", {"model": MODEL})
            assert status == 202, body
            wait_until(lambda base=base: get_json(base, "/admin/state")["runner"] == "ready", "charge")
        assert fleet_threads() == []
    finally:
        solo.shutdown()
        lonely.shutdown()


def test_role_does_not_change_while_a_model_is_loaded(node):
    """Quitter le role master detache les replicas, et y revenir ne repousse rien : refuse modele charge."""
    for start, other in (("master", "replica"), ("replica", "master")):
        engine, base = node(
            f"n-{start}", role=start, cluster_secret=SECRET, runner_factory=fake_runner_factory
        )
        try:
            put_model(engine.config.models_dir, MODEL, MODEL_FILES)
            status, body = post_json(base, "/admin/load", {"model": MODEL})
            assert status == 202, body
            wait_until(lambda base=base: get_json(base, "/admin/state")["runner"] == "ready", "charge")
            status, body = post_json(base, "/admin/role", {"role": other})
            assert (status, body["error"]["type"]) == (409, "busy"), body
            assert engine.config.role == start
            # Le meme role : accepte, sans effet.
            assert post_json(base, "/admin/role", {"role": start})[0] == 200
            assert post_json(base, "/admin/unload", {})[0] == 200
            assert post_json(base, "/admin/role", {"role": other})[0] == 200
            assert engine.config.role == other
        finally:
            engine.shutdown()


def test_shows_compares_the_batch_mode_too():
    from one.replicas import _shows

    state = {"runner": "ready", "model": "m", "batch": True}
    assert _shows(state, "m", True)
    assert not _shows(state, "m", False)
    # Un replica d'une version sans `batch` dans son etat : il ne montre jamais le mode lot.
    assert not _shows({"runner": "ready", "model": "m"}, "m", True)
    assert _shows({"runner": "ready", "model": "m"}, "m", False)
