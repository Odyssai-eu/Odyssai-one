"""Synchronisation cote replica : manifeste, reception, reprise, empreintes, disque, confiance, routes.

Un vrai master (fixture `node`) sert le modele ; le replica le recoit. Un relais HTTP de test (127.0.0.1)
se place entre les deux : il relaie les requetes telles quelles (en-tetes de signature compris), et le test
peut couper une reponse apres N octets, corrompre un octet, retarder, ou reecrire le manifeste. Le master
n'est jamais modifie. Attentes bornees (`downloads.wait`), jamais de delai fixe comme synchronisation.
Aucun test ne contacte Internet.
"""

import collections
import hashlib
import http.server
import json
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest
from one.app import Engine
from one.cluster_auth import signed_request
from one.models import ORIGIN_NAME
from one.supervisor import Runner
from one.sync_replica import SyncError

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
SECRET = "a1" * 32
OTHER = "c3" * 32
TIMEOUT = 5
MODEL = "acme/Demo"
CONFIG = b'{"model_type": "demo"}'
WEIGHTS = bytes(range(256)) * 4  # 1024 octets
SUB = b"sous-dossier : vocabulaire"
FILES = {"config.json": CONFIG, "model.safetensors": WEIGHTS, "tokenizer/vocab.json": SUB}
HOP_BY_HOP = {"host", "connection", "accept-encoding", "content-length"}
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


# --- relais de test ---------------------------------------------------------------------------------


class Relay:
    """Relais HTTP vers `target`. Regles par chemin de fichier (`path` de la requete), reglees par le test."""

    def __init__(self, target: str):
        self.target = target
        self.hits: collections.Counter = collections.Counter()  # "manifest" ou chemin de fichier
        self.ranges: list[tuple[str, str | None]] = []
        self.cuts: dict[str, list[int]] = {}  # chemin -> octets du corps a relayer, par reponse
        self.corrupt: collections.Counter = collections.Counter()  # chemin -> reponses a alterer
        self.delay_s = 0.0  # pause avant chaque reponse de fichier
        self.manifest_fn = None  # reecrit le corps du manifeste
        self._lock = threading.Lock()
        relay = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                relay._serve(self)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.address = f"127.0.0.1:{self._httpd.server_address[1]}"
        threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()

    def _serve(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        parts = urlsplit(handler.path)
        is_manifest = parts.path == "/cluster/model/manifest"
        name = "manifest" if is_manifest else parse_qs(parts.query).get("path", [""])[0]
        with self._lock:
            self.hits[name] += 1
            if not is_manifest:
                self.ranges.append((name, handler.headers.get("Range")))
            delay = 0.0 if is_manifest else self.delay_s
            queue = None if is_manifest else self.cuts.get(name)
            limit = queue.pop(0) if queue else None
            flip = not is_manifest and self.corrupt[name] > 0
            if flip:
                self.corrupt[name] -= 1
            rewrite = self.manifest_fn if is_manifest else None
        if delay:
            time.sleep(delay)
        headers = {key: value for key, value in handler.headers.items() if key.lower() not in HOP_BY_HOP}
        try:
            with _OPENER.open(
                urllib.request.Request(self.target + handler.path, headers=headers), timeout=TIMEOUT
            ) as r:
                status, upstream, body = r.status, r.headers, r.read()
        except urllib.error.HTTPError as err:
            status, upstream, body = err.code, err.headers, err.read()
        if rewrite is not None:
            body = rewrite(body)
        if flip and body:
            body = bytes([body[0] ^ 0xFF]) + body[1:]
        handler.send_response(status)
        for key in ("Content-Type", "Content-Range", "Accept-Ranges"):
            if upstream.get(key):
                handler.send_header(key, upstream.get(key))
        handler.send_header("Content-Length", str(len(body)))
        handler.end_headers()
        try:
            handler.wfile.write(body if limit is None else body[:limit])
            handler.wfile.flush()
        except OSError:
            return
        if limit is not None:
            # Coupure : la reponse annonce le corps entier, mais la connexion tombe apres `limit` octets.
            handler.close_connection = True


# --- scene : master, replica, relais ----------------------------------------------------------------


def write_model(folder: Path, files: dict[str, bytes]) -> None:
    for rel, data in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class Scene:
    """Un master qui sert `files` sous `MODEL`, un replica vide (meme secret), un relais entre les deux."""

    def __init__(self, node, files: dict[str, bytes] = FILES, runner_factory=None):
        self.files = files
        self.master, self.master_base = node("master", role="master", cluster_secret=SECRET)
        write_model(self.master.config.models_dir / MODEL, files)
        self.replica, self.replica_base = node(
            "replica", role="replica", cluster_secret=SECRET, runner_factory=runner_factory
        )
        self.replica.downloads.retry_base_s = 0.01
        self.models = self.replica.config.models_dir
        self.final = self.models / MODEL
        self.partial = self.models / (MODEL + ".partial")
        self.relay = Relay(self.master_base)

    def pull(self, model_id: str = MODEL) -> dict:
        return self.replica.puller.pull(self.relay.address, model_id)

    def settle(self) -> dict:
        self.replica.downloads.wait(TIMEOUT)
        return self.replica.puller.state()

    def file_hits(self) -> dict[str, int]:
        return {key: value for key, value in self.relay.hits.items() if key != "manifest"}

    def ranges_for(self, name: str) -> list[str | None]:
        return [rng for path, rng in self.relay.ranges if path == name]

    def close(self) -> None:
        self.relay.stop()


@pytest.fixture
def scene(node):
    made = []

    def build(**kwargs) -> Scene:
        made.append(Scene(node, **kwargs))
        return made[-1]

    yield build
    for item in made:
        item.close()


def call(base: str, method: str, path: str, payload=None, secret: str | None = SECRET) -> tuple[int, dict]:
    """Requete HTTP vers `base`. Signee avec `secret` (None : sans signature)."""
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    url = base + path
    if secret is None:
        request = urllib.request.Request(url, data=body, method=method)
        if body is not None:
            request.add_header("Content-Type", "application/json")
    else:
        request = signed_request(secret, method, url, body)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def rewrite(change):
    """Transforme le manifeste servi : `change(dict) -> dict`."""
    return lambda body: json.dumps(change(json.loads(body.decode("utf-8")))).encode("utf-8")


# --- synchro complete --------------------------------------------------------------------------------


def test_full_sync_installs_the_model_byte_for_byte(scene):
    s = scene()
    assert s.pull()["state"] in ("verifying", "running")
    state = s.settle()
    assert state["state"] == "done", state
    assert state["error"] is None
    for rel, data in FILES.items():
        assert (s.final / rel).read_bytes() == data
    assert not s.partial.exists()
    origin = json.loads((s.final / ORIGIN_NAME).read_text(encoding="utf-8"))
    assert origin == {"source": "master", "id": MODEL, "files": {rel: sha(d) for rel, d in FILES.items()}}
    status, body = call(s.replica_base, "GET", "/admin/models/local", secret=None)
    assert status == 200
    assert MODEL in [item["id"] for item in body["models"]]


# --- reprise, coupures, empreintes -------------------------------------------------------------------


def test_cut_twice_mid_file_resumes_from_the_right_offsets(scene):
    s = scene()
    half = len(WEIGHTS) // 2
    s.relay.cuts["model.safetensors"] = [half, 128]
    s.pull()
    assert s.settle()["state"] == "done"
    assert s.ranges_for("model.safetensors") == [None, f"bytes={half}-", f"bytes={half + 128}-"]
    assert s.relay.hits["config.json"] == 1
    assert s.relay.hits["tokenizer/vocab.json"] == 1
    assert (s.final / "model.safetensors").read_bytes() == WEIGHTS


def test_five_cuts_in_a_row_still_finish(scene):
    s = scene()
    s.relay.cuts["model.safetensors"] = [10] * 5
    s.pull()
    assert s.settle()["state"] == "done"
    assert s.relay.hits["model.safetensors"] == 6
    assert (s.final / "model.safetensors").read_bytes() == WEIGHTS


def test_a_cut_on_every_attempt_is_an_error_and_keeps_the_partial(scene):
    s = scene()
    s.relay.cuts["model.safetensors"] = [10] * 6  # tentative initiale + 5 reprises
    s.pull()
    state = s.settle()
    assert state["state"] == "error"
    assert "model.safetensors" in state["error"]
    assert s.relay.hits["model.safetensors"] == 6
    assert (s.partial / "model.safetensors").stat().st_size == 60
    assert not s.final.exists()


def test_wrong_hash_once_is_downloaded_again_from_zero(scene):
    s = scene()
    s.relay.corrupt["model.safetensors"] = 1
    s.pull()
    assert s.settle()["state"] == "done"
    assert s.ranges_for("model.safetensors") == [None, None]
    assert (s.final / "model.safetensors").read_bytes() == WEIGHTS


def test_wrong_hash_twice_is_an_error_naming_the_file(scene):
    s = scene()
    s.relay.corrupt["model.safetensors"] = 2
    s.pull()
    state = s.settle()
    assert state["state"] == "error"
    assert "model.safetensors" in state["error"]
    assert "sha256" in state["error"]
    assert s.relay.hits["model.safetensors"] == 2
    assert not s.final.exists()


# --- modele deja present -----------------------------------------------------------------------------


def test_up_to_date_model_is_done_without_any_file_request(scene):
    s = scene()
    write_model(s.models / MODEL, FILES)
    stamps = {p: p.stat().st_mtime_ns for p in [s.final, *(s.final / r for r in FILES)]}
    s.pull()
    assert s.settle()["state"] == "done"
    assert s.file_hits() == {}
    assert {p: p.stat().st_mtime_ns for p in stamps} == stamps
    assert not s.partial.exists()


def test_installed_model_with_one_different_file_fetches_only_that_file(scene):
    s = scene()
    changed = dict(FILES, **{"model.safetensors": bytes(reversed(WEIGHTS))})
    write_model(s.models / MODEL, changed)
    s.pull()
    assert s.settle()["state"] == "done"
    assert s.file_hits() == {"model.safetensors": 1}
    for rel, data in FILES.items():
        assert (s.final / rel).read_bytes() == data


def test_not_enough_disk_is_an_error_and_creates_nothing(scene):
    s = scene()
    s.replica.downloads._free_bytes = lambda path: 0
    state = s.pull()
    assert state["state"] == "error"
    assert state["error"] == "not_enough_disk"
    assert not (s.models / "acme").exists()
    assert s.file_hits() == {}


# --- manifeste invalide, secret, master -------------------------------------------------------------


@pytest.mark.parametrize(
    "change",
    [
        lambda m: {**m, "files": [{**m["files"][0], "path": "../x"}, *m["files"][1:]]},
        lambda m: {**m, "files": [{**m["files"][0], "sha256": "abc"}, *m["files"][1:]]},
        lambda m: {**m, "id": "autre/Modele"},
    ],
    ids=["chemin ../x", "sha256 trop court", "id different"],
)
def test_invalid_manifest_raises_and_writes_nothing(scene, tmp_path, change):
    s = scene()
    s.relay.manifest_fn = rewrite(change)
    # Le cache d'empreintes du master (son propre dossier) n'est pas en cause : on regarde le replica.
    replica_root = s.models.parent
    before = set(replica_root.rglob("*"))
    with pytest.raises(SyncError):
        s.pull()
    assert set(replica_root.rglob("*")) == before


def test_wrong_secret_is_refused_by_the_master(scene):
    s = scene()
    s.replica.config.cluster_secret = OTHER
    with pytest.raises(SyncError):
        s.pull()
    assert s.file_hits() == {}


def test_no_cluster_secret_is_a_sync_error(scene):
    s = scene()
    s.replica.config.cluster_secret = None
    with pytest.raises(SyncError):
        s.pull()


# --- routes HTTP -------------------------------------------------------------------------------------


def test_master_triggers_sync_over_signed_http_then_state_is_done(scene):
    s = scene()
    master_port = int(s.master_base.rsplit(":", 1)[1])
    status, body = call(s.replica_base, "POST", "/cluster/sync", {"id": MODEL, "port": master_port})
    assert status == 202, body
    s.replica.downloads.wait(TIMEOUT)
    status, state = call(s.replica_base, "GET", "/cluster/sync")
    assert status == 200
    assert state["state"] == "done", state
    assert (s.final / "model.safetensors").read_bytes() == WEIGHTS


def test_sync_post_answers_202_while_hashing_and_up_to_date_model_makes_no_file_request(scene):
    s = scene()
    write_model(s.models / MODEL, FILES)  # deja installe, identique au master
    gate = threading.Event()

    def hash_file(path: Path) -> str:
        gate.wait(TIMEOUT)
        return sha(path.read_bytes())

    s.replica.downloads.hasher = hash_file
    master_port = int(s.master_base.rsplit(":", 1)[1])
    began = time.monotonic()
    status, body = call(s.replica_base, "POST", "/cluster/sync", {"id": MODEL, "port": master_port})
    assert time.monotonic() - began < 0.5
    assert status == 202, body
    status, state = call(s.replica_base, "GET", "/cluster/sync")
    assert (status, state["state"]) == (200, "verifying")
    gate.set()
    assert s.replica.downloads.wait(TIMEOUT)
    status, state = call(s.replica_base, "GET", "/cluster/sync")
    assert (status, state["state"]) == (200, "done"), state
    assert s.file_hits() == {}
    assert (s.final / "model.safetensors").read_bytes() == WEIGHTS


def test_unsigned_sync_is_401(scene):
    s = scene()
    status, body = call(s.replica_base, "POST", "/cluster/sync", {"id": MODEL, "port": 9}, secret=None)
    assert status == 401
    assert body["error"]["type"] == "bad_signature"
    assert not s.final.exists()


def test_master_role_refuses_sync_with_not_replica(node):
    engine, base = node("pas-replica", role="master", cluster_secret=SECRET)
    status, body = call(base, "POST", "/cluster/sync", {"id": MODEL, "port": 9})
    assert status == 409
    assert body["error"]["type"] == "not_replica"


@pytest.mark.parametrize(
    "payload",
    [
        {"id": MODEL, "port": 0},
        {"id": MODEL, "port": 70000},
        {"id": MODEL, "port": "80"},
        {"id": MODEL, "port": True},
        {"id": "../x", "port": 9},
        {"port": 9},
    ],
)
def test_invalid_port_or_id_is_400(scene, payload):
    s = scene()
    status, body = call(s.replica_base, "POST", "/cluster/sync", payload)
    assert status == 400, body


def test_second_sync_while_one_runs_is_409_busy(scene):
    s = scene()
    s.relay.delay_s = 0.8
    relay_port = int(s.relay.address.rsplit(":", 1)[1])
    status, _ = call(s.replica_base, "POST", "/cluster/sync", {"id": MODEL, "port": relay_port})
    assert status == 202
    status, body = call(s.replica_base, "POST", "/cluster/sync", {"id": MODEL, "port": relay_port})
    assert status == 409
    assert body["error"]["type"] == "busy"
    s.replica.downloads.wait(TIMEOUT)


# --- confiance -------------------------------------------------------------------------------------


def test_received_model_with_code_loads_without_allow_code(scene, tmp_path):
    def factory(path: str) -> Runner:
        mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
        return Runner([sys.executable, str(FAKE), mode], {"MLX_WORLD_SIZE": "1"})

    code_files = dict(FILES, **{"modeling.py": b"MODELE = 1\n", "mode.txt": b"gen"})
    s = scene(files=code_files, runner_factory=factory)
    s.pull()
    assert s.settle()["state"] == "done"
    engine: Engine = s.replica
    try:
        engine.load(MODEL)  # sans allow_code : le registre de confiance a ete alimente a l'installation
        assert engine.wait_loaded(TIMEOUT)
        assert engine.error is None
        assert engine.loaded()
    finally:
        engine.unload()
