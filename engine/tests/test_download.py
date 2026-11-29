"""Telechargements : fichiers d'un modele dans models_dir, reprise, empreintes, disque, annulation, routes.

Un serveur HTTP de test sur 127.0.0.1 sert les fichiers (en memoire) ; le test regle ses reponses : reprise
ou non, coupure apres N octets, lenteur, 404, compteur de requetes. Aucun test ne contacte Internet.
Attentes par `wait` ou boucle bornee, jamais par un delai fixe. Timeout de 5 s sur chaque requete HTTP.
"""

import collections
import hashlib
import http.client
import http.server
import json
import re
import threading
import time
from pathlib import Path
from urllib.parse import quote, unquote, urlsplit

import one.download as download_mod
import one.server as server
import pytest
from one.app import Engine
from one.config import Config
from one.download import DownloadBusy, Downloads, NotEnoughDisk, file_url, sha256_file
from one.models import HashCancelled

TIMEOUT = 5
GIB = 1024**3
RAM = 16 * GIB
CHUNK = 64 * 1024
BIG = bytes(range(256)) * 400  # 102 400 octets
SMALL = b'{"model_type": "qwen3"}'
NESTED = b"vocabulaire " * 1000
SAFE = b"poids" * 200  # model.safetensors : sans lui, le dossier n'est pas un modele local
HUGE = bytes(range(256)) * 4096  # 1 Mio : assez long pour annuler en cours de route


# --- serveur de test -------------------------------------------------------------------------


class FileServer:
    """Sert `files` (chemin -> octets). Le test regle les reponses avant chaque requete."""

    def __init__(self) -> None:
        self.files: dict[str, bytes] = {}
        self.honor_range = True  # False : le serveur ignore `Range` et repond 200
        self.delay_s = 0.0  # pause entre deux blocs envoyes (pour l'annulation)
        self.block = 4096
        self.cuts: dict[str, int] = {}  # chemin -> nombre d'octets envoyes avant coupure (une fois)
        self.hits: collections.Counter = collections.Counter()
        self.ranges: list[tuple[str, str | None]] = []
        self._lock = threading.Lock()
        srv = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                srv._serve(self)

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def _serve(self, handler: http.server.BaseHTTPRequestHandler) -> None:
        name = unquote(urlsplit(handler.path).path).lstrip("/")
        range_header = handler.headers.get("Range")
        with self._lock:
            self.hits[name] += 1
            self.ranges.append((name, range_header))
            body = self.files.get(name)
            cut = self.cuts.pop(name, None)
            honor, delay, block = self.honor_range, self.delay_s, self.block
        if body is None:
            handler.send_response(404)
            handler.send_header("Content-Length", "0")
            handler.end_headers()
            return
        start, status = 0, 200
        match = re.fullmatch(r"bytes=(\d+)-", range_header or "")
        if match and honor:
            start, status = int(match.group(1)), 206
        payload = body[start:]
        handler.send_response(status)
        handler.send_header("Content-Length", str(len(payload)))
        if status == 206:
            handler.send_header("Content-Range", f"bytes {start}-{len(body) - 1}/{len(body)}")
        handler.end_headers()
        sent = 0
        try:
            while sent < len(payload):
                if cut is not None and sent >= cut:
                    handler.close_connection = True
                    return
                end = min(sent + block, len(payload))
                if cut is not None:
                    end = min(end, cut)
                handler.wfile.write(payload[sent:end])
                handler.wfile.flush()
                sent = end
                if delay:
                    time.sleep(delay)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def url(self, path: str = "") -> str:
        return f"{self.base}/{path}"

    def stop(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()


@pytest.fixture
def srv():
    server_ = FileServer()
    yield server_
    server_.stop()


def make_entry(base: str, model_id: str, files: dict[str, bytes], corrupt: set[str] = frozenset()) -> dict:
    """Entree de modele de source `url`. Les tailles et empreintes viennent des octets servis.

    `corrupt` : chemins dont l'empreinte annoncee est fausse (le contenu servi reste le bon).
    """
    entries = []
    for path, data in files.items():
        digest = sha256_file_bytes(data)
        if path in corrupt:
            digest = "0" * 64
        entries.append({"path": path, "size": len(data), "sha256": digest})
    return {
        "id": model_id,
        "name": model_id,
        "family": None,
        "size_bytes": sum(len(d) for d in files.values()),
        "min_ram_gb": None,
        "modes": ["normal"],
        "source": {"type": "url", "base_url": base},
        "files": entries,
        "notes": "",
    }


def sha256_file_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wait_state(downloads: Downloads, model_id: str, wanted: str, timeout: float = TIMEOUT) -> dict:
    """Attend (borne) que l'etat de `model_id` soit `wanted`. Rend l'etat."""
    deadline = time.monotonic() + timeout
    while True:
        state = next(s for s in downloads.list() if s["id"] == model_id)
        if state["state"] == wanted or time.monotonic() > deadline:
            return state
        time.sleep(0.01)


@pytest.fixture
def downloads_dir(tmp_path) -> Path:
    return tmp_path / "models"


@pytest.fixture
def make_downloads(downloads_dir):
    """Fabrique de `Downloads` ; tous sont arretes proprement a la fin du test."""
    made = []

    def build(**kwargs) -> Downloads:
        kwargs.setdefault("timeout_s", TIMEOUT)
        kwargs.setdefault("chunk_size", CHUNK)
        kwargs.setdefault("free_bytes", lambda path: 100 * GIB)
        manager = Downloads(downloads_dir, **kwargs)
        made.append(manager)
        return manager

    yield build
    for manager in made:
        manager.shutdown(TIMEOUT)


# --- file_url, sha256_file --------------------------------------------------------------------


def test_file_url_for_a_url_source_joins_base_and_path():
    entry = {"source": {"type": "url", "base_url": "https://exemple.org/m/"}}
    assert file_url(entry, "config.json") == "https://exemple.org/m/config.json"


@pytest.mark.parametrize("source", [{"type": "hf", "repo": "acme/modele", "revision": "main"}, {}])
def test_file_url_refuses_any_source_but_url(source):
    with pytest.raises(ValueError, match="source non prise en charge"):
        file_url({"source": source}, "config.json")


def test_file_url_encodes_each_segment_of_the_path():
    entry = {"source": {"type": "url", "base_url": "https://exemple.org/m"}}
    assert file_url(entry, "sous dossier/a b.json") == "https://exemple.org/m/sous%20dossier/a%20b.json"
    assert quote("a b") == "a%20b"


def test_sha256_file_reads_blocks(tmp_path):
    target = tmp_path / "x.bin"
    target.write_bytes(BIG)
    assert sha256_file(target) == sha256_file_bytes(BIG)


# --- telechargement complet ------------------------------------------------------------------


def test_full_download_of_three_files_including_a_subfolder(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG, "tokenizer/vocab.json": NESTED}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Petit", files)
    downloads = make_downloads()

    initial = downloads.start(entry)
    assert initial["state"] in ("verifying", "running")
    assert initial["bytes_total"] == sum(len(d) for d in files.values())
    assert downloads.wait(TIMEOUT)

    (state,) = downloads.list()
    assert state["state"] == "done"
    assert state["error"] is None
    assert state["bytes_done"] == state["bytes_total"]
    final = downloads_dir / "acme" / "Petit"
    assert final.is_dir()
    assert not (downloads_dir / "acme" / "Petit.partial").exists()
    for path, data in files.items():
        assert (final / path).read_bytes() == data
    origin = json.loads((final / ".odyssai-one-origin.json").read_text(encoding="utf-8"))
    assert origin == {
        "source": "url",
        "id": "acme/Petit",
        "files": {path: sha256_file_bytes(data) for path, data in files.items()},
    }


def test_two_segment_id_creates_the_editor_folder(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "editeur/modele", {"config.json": SMALL})
    downloads = make_downloads()
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "editeur/modele", "done")["state"] == "done"
    assert (downloads_dir / "editeur" / "modele" / "config.json").read_bytes() == SMALL


# --- reprise -------------------------------------------------------------------------------


def test_resume_after_a_cut_asks_for_the_missing_bytes_only(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    srv.cuts["model.safetensors"] = 40960
    entry = make_entry(srv.base, "acme/Coupe", files)
    downloads = make_downloads()

    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    failed = wait_state(downloads, "acme/Coupe", "error")
    assert failed["state"] == "error"
    assert "model.safetensors" in failed["error"]
    partial_file = downloads_dir / "acme" / "Coupe.partial" / "model.safetensors"
    assert partial_file.stat().st_size == 40960
    assert not (downloads_dir / "acme" / "Coupe").exists()

    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Coupe", "done")["state"] == "done"
    assert (downloads_dir / "acme" / "Coupe" / "model.safetensors").read_bytes() == BIG
    assert ("model.safetensors", "bytes=40960-") in srv.ranges
    assert srv.hits["config.json"] == 1, "un fichier complet ne doit pas etre redemande"


def test_server_ignoring_range_gives_the_exact_file_without_doubling(srv, make_downloads, downloads_dir):
    srv.files["model.safetensors"] = BIG
    srv.cuts["model.safetensors"] = 30000
    entry = make_entry(srv.base, "acme/SansRange", {"model.safetensors": BIG})
    downloads = make_downloads()
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/SansRange", "error")["state"] == "error"

    srv.honor_range = False
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/SansRange", "done")["state"] == "done"
    assert (downloads_dir / "acme" / "SansRange" / "model.safetensors").read_bytes() == BIG
    assert ("model.safetensors", "bytes=30000-") in srv.ranges


def test_wrong_sha256_deletes_the_file_names_it_and_keeps_the_others(srv, make_downloads, downloads_dir):
    files = {"a.json": SMALL, "b.bin": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Faux", files, corrupt={"b.bin"})
    downloads = make_downloads()
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    state = wait_state(downloads, "acme/Faux", "error")
    assert state["state"] == "error"
    assert "b.bin" in state["error"]
    partial = downloads_dir / "acme" / "Faux.partial"
    assert not (partial / "b.bin").exists()
    assert (partial / "a.json").read_bytes() == SMALL


def test_valid_file_already_in_partial_is_not_requested(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Present", files)
    partial = downloads_dir / "acme" / "Present.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL)
    downloads = make_downloads()

    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Present", "done")["state"] == "done"
    assert srv.hits["config.json"] == 0
    assert srv.hits["model.safetensors"] == 1


def test_right_size_but_corrupt_file_in_partial_is_downloaded_again(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Corrompu", {"config.json": SMALL})
    partial = downloads_dir / "acme" / "Corrompu.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(b"X" * len(SMALL))
    downloads = make_downloads()

    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Corrompu", "done")["state"] == "done"
    assert srv.hits["config.json"] == 1
    assert (downloads_dir / "acme" / "Corrompu" / "config.json").read_bytes() == SMALL


def test_file_larger_than_declared_in_partial_restarts_from_zero(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Trop", {"config.json": SMALL})
    partial = downloads_dir / "acme" / "Trop.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL + b"en trop")
    downloads = make_downloads()

    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Trop", "done")["state"] == "done"
    assert (downloads_dir / "acme" / "Trop" / "config.json").read_bytes() == SMALL


# --- disque --------------------------------------------------------------------------------


def test_not_enough_disk_creates_nothing_and_reports_both_sizes(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Plein", {"config.json": SMALL})
    downloads = make_downloads(free_bytes=lambda path: 1000)

    with pytest.raises(NotEnoughDisk) as raised:
        downloads.start(entry)
    assert raised.value.free_bytes == 1000
    assert raised.value.needed_bytes == len(SMALL) + 2 * GIB
    assert not downloads_dir.exists()
    assert downloads.list() == []


def test_the_two_gib_margin_is_counted_exactly(srv, make_downloads):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Marge", {"config.json": SMALL})
    needed = len(SMALL) + 2 * GIB
    refused = make_downloads(free_bytes=lambda path: needed - 1)
    with pytest.raises(NotEnoughDisk):
        refused.start(entry)
    accepted = make_downloads(free_bytes=lambda path: needed)
    accepted.start(entry)
    assert accepted.wait(TIMEOUT)


def test_bytes_already_downloaded_are_not_counted_again(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Deja", files)
    partial = downloads_dir / "acme" / "Deja.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL)
    # Il reste BIG octets a telecharger : la marge seule doit suffire quand le reste est compte.
    free = len(BIG) + 2 * GIB
    downloads = make_downloads(free_bytes=lambda path: free)
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Deja", "done")["state"] == "done"


# --- annulation, concurrence -----------------------------------------------------------------


def test_cancel_during_a_slow_download_keeps_the_partial_then_resumes(srv, make_downloads, downloads_dir):
    files = {"model.safetensors": HUGE}
    srv.files.update(files)
    srv.delay_s, srv.block = 0.02, 16384
    entry = make_entry(srv.base, "acme/Lent", files)
    downloads = make_downloads()

    downloads.start(entry)
    deadline = time.monotonic() + TIMEOUT
    while downloads.list()[0]["bytes_done"] == 0 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert downloads.cancel("acme/Lent") is True
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Lent", "cancelled")["state"] == "cancelled"
    partial_file = downloads_dir / "acme" / "Lent.partial" / "model.safetensors"
    assert 0 < partial_file.stat().st_size < len(HUGE)

    srv.delay_s, srv.block = 0, 4096
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Lent", "done")["state"] == "done"
    assert (downloads_dir / "acme" / "Lent" / "model.safetensors").read_bytes() == HUGE


def test_cancel_refuses_when_nothing_runs_for_that_id(make_downloads):
    downloads = make_downloads()
    assert downloads.cancel("acme/Absent") is False


def test_second_start_while_running_is_busy_and_a_new_start_works_after(srv, make_downloads):
    files = {"model.safetensors": HUGE}
    srv.files.update(files)
    srv.delay_s, srv.block = 0.02, 16384
    entry = make_entry(srv.base, "acme/Occupe", files)
    other = make_entry(srv.base, "acme/Autre", {"config.json": SMALL})
    srv.files["config.json"] = SMALL
    downloads = make_downloads()

    downloads.start(entry)
    with pytest.raises(DownloadBusy):
        downloads.start(other)
    downloads.cancel("acme/Occupe")
    assert downloads.wait(TIMEOUT)

    srv.delay_s, srv.block = 0, 4096
    downloads.start(other)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Autre", "done")["state"] == "done"


def test_list_keeps_one_state_per_id_most_recent_last(srv, make_downloads):
    srv.files["config.json"] = SMALL
    first = make_entry(srv.base, "acme/Un", {"config.json": SMALL})
    second = make_entry(srv.base, "acme/Deux", {"config.json": SMALL})
    downloads = make_downloads()
    downloads.start(first)
    assert downloads.wait(TIMEOUT)
    downloads.start(second)
    assert downloads.wait(TIMEOUT)
    downloads.start(first)
    assert downloads.wait(TIMEOUT)
    assert [state["id"] for state in downloads.list()] == ["acme/Deux", "acme/Un"]


# --- erreurs ---------------------------------------------------------------------------------


def test_missing_file_on_the_server_is_an_error_naming_the_file(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Absent", {"config.json": SMALL, "manquant.bin": BIG})
    downloads = make_downloads()
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    state = wait_state(downloads, "acme/Absent", "error")
    assert state["state"] == "error"
    assert "manquant.bin" in state["error"]
    assert "404" in state["error"]


def test_non_https_non_local_url_is_an_error_without_any_request(make_downloads, monkeypatch, tmp_path):
    calls: list = []
    monkeypatch.setattr(download_mod.urllib.request, "urlopen", lambda *a, **k: calls.append(a))
    entry = make_entry("http://exemple.invalid/m", "acme/Nu", {"config.json": SMALL})
    downloads = make_downloads()
    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    state = wait_state(downloads, "acme/Nu", "error")
    assert "config.json" in state["error"]
    assert calls == []


# --- routes HTTP -------------------------------------------------------------------------------


def call(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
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


@pytest.fixture
def api(serve, tmp_path):
    """Serveur de l'app. Son dossier de modeles est `tmp_path/models`. Rend (base, models_dir, engine)."""
    models_dir = tmp_path / "models"
    engine = Engine(Config(models_dir=models_dir), ram_bytes=lambda: RAM)
    base = serve(engine)
    yield base, models_dir, engine
    engine.downloads.shutdown(TIMEOUT)


def test_the_retired_catalog_and_download_routes_answer_404(api):
    base, _, _ = api
    for method, path in (
        ("GET", "/admin/catalog"),
        ("POST", "/admin/catalog/refresh"),
        ("POST", "/admin/download"),
        ("POST", "/admin/download/cancel"),
    ):
        status, obj = call(base, method, path, {} if method == "POST" else None)
        assert status == 404, path


def test_download_status_route_is_refused_outside_loopback(api, monkeypatch):
    base, _, _ = api
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    status, obj = call(base, "GET", "/admin/downloads")
    assert (status, obj["error"]["type"]) == (403, "forbidden")


def test_set_models_dir_refuses_while_busy_then_the_next_download_goes_to_the_new_folder(
    srv, make_downloads, tmp_path
):
    srv.delay_s = 0.02
    srv.files["acme/Gros/model.safetensors"] = HUGE
    srv.files["acme/Petit/config.json"] = SMALL
    downloads = make_downloads()
    downloads.start(make_entry(f"{srv.base}/acme/Gros", "acme/Gros", {"model.safetensors": HUGE}))
    with pytest.raises(DownloadBusy):
        downloads.set_models_dir(tmp_path / "autre")
    assert downloads.models_dir != tmp_path / "autre"
    assert downloads.cancel("acme/Gros")
    assert downloads.wait(TIMEOUT)
    new = tmp_path / "autre"
    downloads.set_models_dir(new)
    assert downloads.models_dir == new
    downloads.start(make_entry(f"{srv.base}/acme/Petit", "acme/Petit", {"config.json": SMALL}))
    assert downloads.wait(TIMEOUT)
    assert (new / "acme" / "Petit" / "config.json").read_bytes() == SMALL


# --- verification dans le thread : `start` rend la main, etat `verifying` --------------------------


def recording(calls: list[str], gate: threading.Event | None = None):
    """Hacheur injecte : note chaque appel dans `calls`. Avec `gate`, attend qu'elle soit posee (bornee)."""

    def hash_file(path: Path) -> str:
        calls.append(path.name)
        if gate is not None:
            gate.wait(TIMEOUT)
        return sha256_file(path)

    return hash_file


def state_of(downloads: Downloads, model_id: str) -> str:
    return next(s["state"] for s in downloads.list() if s["id"] == model_id)


def test_resume_hashing_runs_in_the_thread_start_returns_at_once(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Lent2", files)
    partial = downloads_dir / "acme" / "Lent2.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL)
    gate = threading.Event()
    downloads = make_downloads(hasher=recording([], gate))

    began = time.monotonic()
    initial = downloads.start(entry)
    assert time.monotonic() - began < 0.5
    assert initial["state"] == "verifying"
    assert state_of(downloads, "acme/Lent2") == "verifying"  # le hachage reste bloque
    assert srv.hits["model.safetensors"] == 0

    srv.delay_s, srv.block = 0.02, 16384  # assez lent pour observer `running`
    gate.set()
    assert wait_state(downloads, "acme/Lent2", "running")["state"] == "running"
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Lent2", "done")["state"] == "done"
    assert srv.hits["config.json"] == 0
    assert (downloads_dir / "acme" / "Lent2" / "model.safetensors").read_bytes() == BIG


def test_everything_present_and_valid_is_verifying_then_done_without_any_request(
    srv, make_downloads, downloads_dir
):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Tout", files)
    partial = downloads_dir / "acme" / "Tout.partial"
    partial.mkdir(parents=True)
    for path, data in files.items():
        (partial / path).write_bytes(data)
    gate = threading.Event()
    calls: list[str] = []
    downloads = make_downloads(hasher=recording(calls, gate))

    assert downloads.start(entry)["state"] == "verifying"
    assert state_of(downloads, "acme/Tout") == "verifying"
    gate.set()
    assert downloads.wait(TIMEOUT)
    assert state_of(downloads, "acme/Tout") == "done"
    assert calls == ["config.json", "model.safetensors"]
    assert sum(srv.hits.values()) == 0
    assert (downloads_dir / "acme" / "Tout" / "model.safetensors").read_bytes() == BIG


def test_corrupt_complete_file_is_found_by_the_thread_and_downloaded_again(
    srv, make_downloads, downloads_dir
):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Corrompu2", {"config.json": SMALL})
    partial = downloads_dir / "acme" / "Corrompu2.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(b"X" * len(SMALL))
    calls: list[str] = []
    downloads = make_downloads(hasher=recording(calls))

    assert downloads.start(entry)["state"] == "verifying"
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Corrompu2", "done")["state"] == "done"
    assert srv.hits["config.json"] == 1
    assert calls == ["config.json", "config.json"]  # verification (fausse), puis apres telechargement
    assert (downloads_dir / "acme" / "Corrompu2" / "config.json").read_bytes() == SMALL


def test_not_enough_disk_is_raised_by_start_without_hashing(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Plein2", files)
    partial = downloads_dir / "acme" / "Plein2.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL)
    calls: list[str] = []
    # Ce qui est deja present (config.json) n'est pas recompte : seul le reste compte, plus la marge.
    needed = len(BIG) + 2 * GIB
    downloads = make_downloads(free_bytes=lambda path: needed - 1, hasher=recording(calls))

    with pytest.raises(NotEnoughDisk) as raised:
        downloads.start(entry)
    assert raised.value.needed_bytes == needed
    assert calls == []
    assert downloads.list() == []
    assert downloads.busy is False


def test_nothing_left_to_write_needs_no_margin(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Plein3", {"config.json": SMALL})
    partial = downloads_dir / "acme" / "Plein3.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL)
    downloads = make_downloads(free_bytes=lambda path: 0)

    assert downloads.start(entry)["state"] == "verifying"
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Plein3", "done")["state"] == "done"
    assert srv.hits["config.json"] == 0


def test_file_larger_than_declared_counts_for_zero_in_the_disk_check(srv, make_downloads, downloads_dir):
    srv.files["config.json"] = SMALL
    entry = make_entry(srv.base, "acme/Trop2", {"config.json": SMALL})
    partial = downloads_dir / "acme" / "Trop2.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL + b"en trop")
    needed = len(SMALL) + 2 * GIB
    downloads = make_downloads(free_bytes=lambda path: needed - 1)

    with pytest.raises(NotEnoughDisk) as raised:
        downloads.start(entry)
    assert raised.value.needed_bytes == needed


def test_cancel_during_verifying_keeps_the_partial_then_resume_is_done(srv, make_downloads, downloads_dir):
    files = {"config.json": SMALL, "model.safetensors": BIG}
    srv.files.update(files)
    entry = make_entry(srv.base, "acme/Annule", files)
    partial = downloads_dir / "acme" / "Annule.partial"
    partial.mkdir(parents=True)
    (partial / "config.json").write_bytes(SMALL)
    (partial / "model.safetensors").write_bytes(BIG[:1000])
    gate = threading.Event()
    downloads = make_downloads(hasher=recording([], gate))

    downloads.start(entry)
    assert state_of(downloads, "acme/Annule") == "verifying"
    assert downloads.cancel("acme/Annule") is True
    gate.set()  # le hachage en cours finit ; la boucle lit l'annulation avant le fichier suivant
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Annule", "cancelled")["state"] == "cancelled"
    assert (partial / "config.json").read_bytes() == SMALL
    assert (partial / "model.safetensors").read_bytes() == BIG[:1000]
    assert sum(srv.hits.values()) == 0

    downloads.start(entry)
    assert downloads.wait(TIMEOUT)
    assert wait_state(downloads, "acme/Annule", "done")["state"] == "done"
    assert (downloads_dir / "acme" / "Annule" / "model.safetensors").read_bytes() == BIG


def test_sha256_file_stops_between_blocks_when_cancelled(tmp_path):
    target = tmp_path / "gros.bin"
    target.write_bytes(bytes(3 * 1024 * 1024))
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(HashCancelled):
        sha256_file(target, cancel)
    assert sha256_file(target, threading.Event()) == hashlib.sha256(bytes(3 * 1024 * 1024)).hexdigest()


def test_start_answers_at_once_while_hashing_and_the_status_route_shows_verifying(api, srv):
    base, models_dir, engine = api
    partial = models_dir / "acme" / "Gros.partial"
    partial.mkdir(parents=True)
    (partial / "model.safetensors").write_bytes(HUGE)
    srv.files["acme/Gros/model.safetensors"] = HUGE
    gate = threading.Event()
    engine.downloads.shutdown(TIMEOUT)
    engine.downloads = Downloads(
        models_dir,
        timeout_s=TIMEOUT,
        chunk_size=CHUNK,
        free_bytes=lambda path: 100 * GIB,
        hasher=recording([], gate),
    )
    entry = make_entry(f"{srv.base}/acme/Gros", "acme/Gros", {"model.safetensors": HUGE})
    try:
        began = time.monotonic()
        state = engine.downloads.start(entry)
        assert time.monotonic() - began < 0.5
        assert state["state"] == "verifying"
        status, obj = call(base, "GET", "/admin/downloads")
        assert (status, obj["downloads"][0]["state"]) == (200, "verifying")
    finally:
        gate.set()
    assert engine.downloads.wait(TIMEOUT)
    assert wait_state(engine.downloads, "acme/Gros", "done")["state"] == "done"
    assert srv.hits["acme/Gros/model.safetensors"] == 0
    assert (models_dir / "acme" / "Gros" / "model.safetensors").read_bytes() == HUGE
