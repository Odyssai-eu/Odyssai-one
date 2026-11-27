"""Catalogue : validation du manifeste, cache disque, refresh, routes /admin/catalog et demarrage.

Un petit serveur HTTP sur 127.0.0.1 sert le manifeste ; le test change sa reponse, ou l'arrete pour
simuler le hors-ligne. Aucun test ne contacte Internet. Timeout de 5 s sur chaque requete HTTP.
"""

import http.client
import http.server
import json
import socket
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import one.catalog as catalog_mod
import one.server as server
import pytest
from one.app import Engine
from one.catalog import Catalog, validate
from one.config import Config

pytestmark = pytest.mark.usefixtures("catalog_net")

TIMEOUT = 5
SHA = "ab" * 32
GIB = 1024**3
EXAMPLE = Path(__file__).resolve().parent / "data" / "models.example.json"
CONFIG_TEXT = json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})
MODEL_ID = "mlx-community/Qwen3-4B-4bit"


def entry(**changes) -> dict:
    """Entree valide de type hf. Une valeur None retire la cle."""
    base = {
        "id": MODEL_ID,
        "name": "Qwen3 4B",
        "family": "qwen3",
        "size_bytes": 2400000000,
        "min_ram_gb": 8,
        "modes": ["normal", "replica"],
        "source": {"type": "hf", "repo": MODEL_ID, "revision": "main"},
        "files": [{"path": "config.json", "size": 1200, "sha256": SHA}],
        "notes": "texte libre",
    }
    for key, value in changes.items():
        if value is None:
            base.pop(key, None)
        else:
            base[key] = value
    return base


def manifest(*models) -> dict:
    return {"schema": 1, "models": list(models)}


def _broken(change):
    def build():
        raw = entry()
        change(raw)
        return raw

    return build


BROKEN = {
    "non-objet": lambda: "texte",
    "id absent": _broken(lambda e: e.pop("id")),
    "id vide": _broken(lambda e: e.update(id="")),
    "id non chaine": _broken(lambda e: e.update(id=3)),
    "id avec ..": _broken(lambda e: e.update(id="../x")),
    "id absolu": _broken(lambda e: e.update(id="/abs")),
    "id avec antislash": _broken(lambda e: e.update(id="a\\b")),
    "id a trois segments": _broken(lambda e: e.update(id="a/b/c")),
    "id a segment vide": _broken(lambda e: e.update(id="a//b")),
    "id a segment point": _broken(lambda e: e.update(id="./x")),
    "source absente": _broken(lambda e: e.pop("source")),
    "source non objet": _broken(lambda e: e.update(source="hf")),
    "type inconnu": _broken(lambda e: e.update(source={"type": "s3", "repo": "a/b"})),
    "hf sans repo": _broken(lambda e: e.update(source={"type": "hf"})),
    "url sans base_url": _broken(lambda e: e.update(source={"type": "url"})),
    "url en http": _broken(lambda e: e.update(source={"type": "url", "base_url": "http://exemple.org/m/"})),
    "files absent": _broken(lambda e: e.pop("files")),
    "files non liste": _broken(lambda e: e.update(files={"path": "config.json"})),
    "files vide": _broken(lambda e: e.update(files=[])),
    "fichier sans path": _broken(lambda e: e.update(files=[{"size": 1, "sha256": SHA}])),
    "chemin absolu": _broken(lambda e: e.update(files=[{"path": "/etc/passwd", "size": 1, "sha256": SHA}])),
    "chemin avec ..": _broken(lambda e: e.update(files=[{"path": "../x", "size": 1, "sha256": SHA}])),
    "taille negative": _broken(lambda e: e.update(files=[{"path": "a", "size": -1, "sha256": SHA}])),
    "taille non entiere": _broken(lambda e: e.update(files=[{"path": "a", "size": "12", "sha256": SHA}])),
    "sha256 trop court": _broken(lambda e: e.update(files=[{"path": "a", "size": 1, "sha256": "ab"}])),
    "sha256 non hexa": _broken(lambda e: e.update(files=[{"path": "a", "size": 1, "sha256": "g" * 64}])),
}


# --- validate --------------------------------------------------------------------------------


def test_example_manifest_keeps_both_entries():
    kept = validate(json.loads(EXAMPLE.read_text(encoding="utf-8")))
    assert [m["id"] for m in kept] == ["mlx-community/Qwen3-4B-4bit", "acme/local-7b"]
    assert kept[0]["source"] == {"type": "hf", "repo": "mlx-community/Qwen3-4B-4bit", "revision": "main"}
    assert kept[1]["source"] == {"type": "url", "base_url": "https://models.example.org/acme/local-7b/"}
    assert kept[1]["modes"] == ["decision"]


@pytest.mark.parametrize("name", sorted(BROKEN))
def test_a_broken_entry_is_dropped_and_its_neighbours_kept(name):
    kept = validate(manifest(BROKEN[name](), entry(id="acme/Autre")))
    assert [m["id"] for m in kept] == ["acme/Autre"]


@pytest.mark.parametrize(
    "bad",
    [
        ["liste"],
        "texte",
        {"schema": 2, "models": [entry()]},
        {"schema": True, "models": [entry()]},
        {"models": [entry()]},
        {"schema": 1, "models": "pas une liste"},
    ],
)
def test_unusable_manifest_gives_no_entry(bad):
    assert validate(bad) == []


def test_schema_one_without_valid_entries_is_an_empty_list():
    assert validate(manifest(entry(files=[]))) == []


def test_duplicate_id_keeps_only_the_first():
    kept = validate(manifest(entry(notes="premier"), entry(notes="second")))
    assert [(m["id"], m["notes"]) for m in kept] == [(MODEL_ID, "premier")]


def test_valid_entry_keeps_only_the_normalized_keys():
    raw = {
        "id": "x/y",
        "source": {"type": "hf", "repo": "x/y", "extra": True},
        "files": [
            {"path": "config.json", "size": 10, "sha256": SHA, "extra": 1},
            {"path": "w.safetensors", "size": 90, "sha256": SHA},
        ],
        "autre": "ignore",
    }
    (kept,) = validate(manifest(raw))
    assert kept == {
        "id": "x/y",
        "name": "x/y",
        "family": None,
        "size_bytes": 100,
        "min_ram_gb": None,
        "modes": ["normal"],
        "source": {"type": "hf", "repo": "x/y", "revision": "main"},
        "files": [
            {"path": "config.json", "size": 10, "sha256": SHA},
            {"path": "w.safetensors", "size": 90, "sha256": SHA},
        ],
        "notes": "",
    }


def test_invalid_optional_values_fall_back_to_defaults():
    raw = entry(
        size_bytes="beaucoup", min_ram_gb="huit", modes=["inconnu"], name=None, family=None, notes=None
    )
    (kept,) = validate(manifest(raw))
    assert (kept["size_bytes"], kept["min_ram_gb"], kept["modes"]) == (1200, None, ["normal"])
    assert (kept["name"], kept["family"], kept["notes"]) == (MODEL_ID, None, "")


def test_known_modes_are_kept_in_order_without_duplicates():
    (kept,) = validate(manifest(entry(modes=["decision", "x", "normal", "decision"])))
    assert kept["modes"] == ["decision", "normal"]


# --- refresh avec un serveur local ------------------------------------------------------------


class Remote:
    """Serveur HTTP de test sur 127.0.0.1 : rend `body` avec `status`, et compte les requetes."""

    def __init__(self) -> None:
        self.status = 200
        self.body = b""
        self.hits = 0
        self.publish(manifest(entry()))
        remote = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                remote.hits += 1
                self.send_response(remote.status)
                self.send_header("Content-Length", str(len(remote.body)))
                self.end_headers()
                try:
                    self.wfile.write(remote.body)
                except (BrokenPipeError, ConnectionResetError):
                    pass  # le client a lu ce qu'il voulait (corps trop gros) et ferme

            def log_message(self, format: str, *args: object) -> None:
                pass

        self._httpd: http.server.ThreadingHTTPServer | None = http.server.ThreadingHTTPServer(
            ("127.0.0.1", 0), Handler
        )
        self.url = f"http://127.0.0.1:{self._httpd.server_address[1]}/models.json"
        threading.Thread(
            target=self._httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def publish(self, obj) -> None:
        self.body = obj if isinstance(obj, bytes) else json.dumps(obj).encode("utf-8")

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None


@pytest.fixture
def remote():
    srv = Remote()
    yield srv
    srv.stop()


@pytest.fixture
def cache(tmp_path) -> Path:
    return tmp_path / "cache" / "catalog.json"


def ids(cat: Catalog) -> list[str]:
    return [m["id"] for m in cat.models]


def test_successful_refresh_sets_the_state_and_writes_the_cache(remote, cache):
    cat = Catalog(remote.url, cache, timeout_s=TIMEOUT)
    before = time.time()
    assert cat.refresh() is True
    assert ids(cat) == [MODEL_ID]
    assert isinstance(cat.fetched_at, float) and before <= cat.fetched_at <= time.time()
    assert cat.stale is False
    assert cat.last_error is None
    assert cat.get(MODEL_ID)["min_ram_gb"] == 8
    assert cat.get("absent") is None
    saved = json.loads(cache.read_text(encoding="utf-8"))
    assert set(saved) == {"fetched_at", "manifest"}
    assert saved["fetched_at"] == cat.fetched_at
    assert saved["manifest"] == json.loads(remote.body)


def test_a_manifest_with_no_valid_model_is_still_a_success(remote, cache):
    remote.publish(manifest(entry(files=[])))
    cat = Catalog(remote.url, cache, timeout_s=TIMEOUT)
    assert cat.refresh() is True
    assert cat.models == []
    assert cat.stale is False


def test_no_cache_path_writes_nothing(remote, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cat = Catalog(remote.url, None, timeout_s=TIMEOUT)
    assert cat.refresh() is True
    assert ids(cat) == [MODEL_ID]
    assert list(tmp_path.iterdir()) == []


def test_offline_after_a_success_serves_the_cached_models(remote, cache):
    assert Catalog(remote.url, cache, timeout_s=TIMEOUT).refresh() is True
    remote.stop()
    later = Catalog(remote.url, cache, timeout_s=TIMEOUT)
    assert later.load_cache() is True
    assert later.stale is True
    assert ids(later) == [MODEL_ID]
    assert later.refresh() is False
    assert ids(later) == [MODEL_ID]
    assert later.stale is True
    assert later.last_error


def test_failed_refresh_with_empty_state_loads_the_cache(remote, cache):
    assert Catalog(remote.url, cache, timeout_s=TIMEOUT).refresh() is True
    remote.stop()
    cat = Catalog(remote.url, cache, timeout_s=TIMEOUT)
    assert cat.refresh() is False
    assert ids(cat) == [MODEL_ID]
    assert cat.fetched_at is not None
    assert cat.stale is True


def test_offline_without_cache_gives_an_empty_list_and_no_exception(remote, cache):
    remote.stop()
    cat = Catalog(remote.url, cache, timeout_s=TIMEOUT)
    assert cat.load_cache() is False
    assert cat.refresh() is False
    assert cat.models == []
    assert cat.fetched_at is None
    assert cat.stale is True
    assert cat.last_error
    assert not cache.exists()


@pytest.mark.parametrize(
    "status, body",
    [
        (500, b"erreur"),
        (200, b"{pas du json"),
        (200, json.dumps({"schema": 2, "models": []}).encode("utf-8")),
        (200, b'{"schema": 1, "models": [], "pad": "' + b"x" * (5 * 1024 * 1024) + b'"}'),
    ],
    ids=["http-500", "json-invalide", "schema-2", "plus-de-5-mo"],
)
def test_failed_refresh_keeps_the_previous_state(remote, cache, status, body):
    cat = Catalog(remote.url, cache, timeout_s=TIMEOUT)
    assert cat.refresh() is True
    fetched = cat.fetched_at
    remote.status = status
    remote.publish(body)
    assert cat.refresh() is False
    assert ids(cat) == [MODEL_ID]
    assert cat.fetched_at == fetched
    assert cat.stale is True
    assert cat.last_error
    assert json.loads(cache.read_text(encoding="utf-8"))["fetched_at"] == fetched


@pytest.mark.parametrize(
    "content",
    ["{pas du json", json.dumps([1, 2]), json.dumps({"fetched_at": "hier", "manifest": manifest()})],
    ids=["json-invalide", "liste", "fetched-at-texte"],
)
def test_corrupt_cache_loads_nothing_and_does_not_raise(cache, content):
    cache.parent.mkdir(parents=True)
    cache.write_text(content, encoding="utf-8")
    cat = Catalog("https://exemple.invalid/models.json", cache, timeout_s=TIMEOUT)
    assert cat.load_cache() is False
    assert cat.models == []
    assert cat.fetched_at is None
    assert cat.stale is True
    assert cat.last_error


def test_non_https_url_is_refused_without_any_request(tmp_path, monkeypatch):
    calls: list = []
    monkeypatch.setattr(catalog_mod.urllib.request, "urlopen", lambda *a, **k: calls.append(a))
    cat = Catalog("http://exemple.invalid/models.json", tmp_path / "catalog.json", timeout_s=TIMEOUT)
    assert cat.refresh() is False
    assert calls == []
    assert cat.stale is True
    assert cat.last_error
    assert not (tmp_path / "catalog.json").exists()


# --- demarrage --------------------------------------------------------------------------------


def test_startup_loads_the_cache_and_does_not_wait_for_a_silent_server(tmp_path):
    cache = tmp_path / "cache" / "catalog.json"
    cache.parent.mkdir(parents=True)
    cache.write_text(json.dumps({"fetched_at": 1.0, "manifest": manifest(entry())}), encoding="utf-8")
    # Un serveur qui accepte la connexion et ne repond jamais.
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    try:
        port = listener.getsockname()[1]
        engine = Engine(
            Config(catalog_url=f"http://127.0.0.1:{port}/models.json", models_dir=tmp_path / "models"),
            cache_dir=cache.parent,
        )
        engine.catalog.timeout_s = TIMEOUT
        started = time.monotonic()
        engine.startup()
        assert time.monotonic() - started < 1
        assert ids(engine.catalog) == [MODEL_ID]
        assert engine.catalog.stale is True
    finally:
        listener.close()


# --- routes /admin/catalog ----------------------------------------------------------------------


def call(base: str, method: str, path: str, payload=None) -> tuple[int, str]:
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read().decode("utf-8")
    finally:
        conn.close()


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    status, raw = call(base, method, path, payload)
    return status, json.loads(raw)


RAM = 16 * GIB
CATALOG = manifest(
    entry(id="mlx-community/Qwen3-4B-4bit", min_ram_gb=8),
    entry(id="acme/Big-70B", min_ram_gb=64, source={"type": "hf", "repo": "acme/Big-70B"}),
    entry(id="acme/Sans-Minimum", min_ram_gb=None, source={"type": "hf", "repo": "acme/Sans-Minimum"}),
    entry(id="acme/Pile-Juste", min_ram_gb=16, source={"type": "hf", "repo": "acme/Pile-Juste"}),
)


def make_model(folder: Path) -> None:
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(CONFIG_TEXT, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * 100)


@pytest.fixture
def api(serve, tmp_path, remote):
    """Serveur dont le catalogue est `remote`, le dossier de modeles `tmp_path/models`, la RAM 16 Go."""
    engine = Engine(
        Config(models_dir=tmp_path / "models", catalog_url=remote.url),
        cache_dir=tmp_path / "cache",
        ram_bytes=lambda: RAM,
    )
    return serve(engine), tmp_path / "models"


def test_catalog_view_marks_installed_and_fits(api, remote):
    base, models_dir = api
    remote.publish(CATALOG)
    make_model(models_dir / "mlx-community" / "Qwen3-4B-4bit")
    status, refreshed = js(base, "POST", "/admin/catalog/refresh")
    assert status == 200
    hits = remote.hits

    status, obj = js(base, "GET", "/admin/catalog")
    assert status == 200
    assert remote.hits == hits, "GET /admin/catalog ne doit jamais toucher au reseau"
    assert obj == refreshed
    assert (obj["stale"], obj["error"]) == (False, None)
    assert isinstance(obj["fetched_at"], float)
    view = {m["id"]: m for m in obj["models"]}
    assert (view[MODEL_ID]["installed"], view[MODEL_ID]["fits"]) == (True, True)
    assert (view["acme/Big-70B"]["installed"], view["acme/Big-70B"]["fits"]) == (False, False)
    assert (view["acme/Sans-Minimum"]["installed"], view["acme/Sans-Minimum"]["fits"]) == (False, True)
    assert view["acme/Pile-Juste"]["fits"] is True
    assert view[MODEL_ID]["source"] == {"type": "hf", "repo": MODEL_ID, "revision": "main"}


def test_refresh_route_picks_up_a_changed_manifest(api, remote):
    base, _ = api
    remote.publish(manifest(entry(id="acme/Un")))
    _, first = js(base, "POST", "/admin/catalog/refresh")
    assert [m["id"] for m in first["models"]] == ["acme/Un"]
    remote.publish(manifest(entry(id="acme/Un"), entry(id="acme/Deux")))
    _, second = js(base, "POST", "/admin/catalog/refresh")
    assert [m["id"] for m in second["models"]] == ["acme/Un", "acme/Deux"]


def test_refresh_route_reports_a_failure_with_200(api, remote):
    base, _ = api
    remote.status = 500
    remote.publish(b"erreur")
    status, obj = js(base, "POST", "/admin/catalog/refresh")
    assert status == 200
    assert obj["stale"] is True
    assert obj["error"]
    assert obj["models"] == []


def test_catalog_routes_are_refused_outside_loopback(api, remote, monkeypatch):
    base, _ = api
    hits = remote.hits
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    for method, path in (("GET", "/admin/catalog"), ("POST", "/admin/catalog/refresh")):
        status, obj = js(base, method, path)
        assert (status, obj["error"]["type"]) == (403, "forbidden")
    assert remote.hits == hits
