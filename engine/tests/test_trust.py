"""Confiance du code d'un modele : registre `trusted-code.json`, empreinte, consentement, telechargement.

Dossiers factices dans `tmp_path`, faux runner comme dans `test_models.py` (mode dans `mode.txt`).
Le modele telecharge passe par un serveur HTTP local (127.0.0.1), jamais par Internet.
"""

import hashlib
import http.server
import json
import os
import sys
import threading
from pathlib import Path
from urllib.parse import unquote, urlsplit

import one.download as download_mod
import pytest
from one import models
from one.app import Engine
from one.config import Config
from one.download import Downloads
from one.supervisor import Runner

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
GIB = 1024**3
BIG_RAM = 10**12
CONFIG_TEXT = json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})
AUTO_MAP = json.dumps({"model_type": "qwen3", "auto_map": {"AutoModel": "modeling.Modele"}})
CONFIG_NAMES = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json")


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def model(
    folder: Path, weights: int = 100, config: str | None = CONFIG_TEXT, mode: str | None = None
) -> Path:
    """Dossier de modele factice. `config=None` : pas de config.json. `mode` : ecrit mode.txt."""
    folder.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (folder / "config.json").write_text(config, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * weights)
    if mode is not None:
        (folder / "mode.txt").write_text(mode, encoding="utf-8")
    return folder


def coded(root: Path, name: str, mode: str = "gen", weights: int = 100) -> Path:
    """Modele avec un fichier Python, chargeable par le faux runner."""
    folder = model(root / name, weights=weights, mode=mode)
    write(folder / "modeling.py", "MODELE = 1\n")
    return folder


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def origin(folder: Path, files: dict[str, str]) -> None:
    """Ecrit l'origine d'un telechargement (source `url`). Documentaire : elle ne donne aucune confiance."""
    write(folder / models.ORIGIN_NAME, json.dumps({"source": "url", "id": folder.name, "files": files}))


def registry(home: Path) -> dict:
    return json.loads((home / "trusted-code.json").read_text(encoding="utf-8"))


def factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE), mode], {"MLX_WORLD_SIZE": "1"})


def call(base: str, method: str, path: str, payload=None) -> tuple[int, str, str]:
    import http.client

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


def served_entry(served: dict, server_base: str, model_id: str, files: dict[str, bytes]) -> dict:
    """Entree de modele (source `url`) dont les fichiers sont servis par `files_server` (sous `model_id/`)."""
    for name, data in files.items():
        served[f"{model_id}/{name}"] = data
    return {
        "id": model_id,
        "source": {"type": "url", "base_url": f"{server_base}/{model_id}"},
        "files": [
            {"path": name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
            for name, data in files.items()
        ],
    }


@pytest.fixture
def ram():
    return {"bytes": BIG_RAM}


@pytest.fixture
def local(serve, tmp_path, ram):
    """Serveur dont le dossier de modeles est `tmp_path/models`, configuration dans `tmp_path/home`."""
    root = tmp_path / "models"
    engine = Engine(
        Config(models_dir=root),
        runner_factory=factory,
        load_timeout_s=TIMEOUT,
        ram_bytes=lambda: ram["bytes"],
        config_path=tmp_path / "home" / "config.json",
    )
    base = serve(engine)
    yield base, engine, root
    engine.shutdown()


@pytest.fixture
def files_server():
    """Sert `served` (chemin -> octets) sur 127.0.0.1. Rend (dictionnaire, URL de base)."""
    served: dict[str, bytes] = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = served.get(unquote(urlsplit(self.path).path).lstrip("/"))
            if body is None:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args) -> None:
            pass

    httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    yield served, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=TIMEOUT)


# --- code_files ------------------------------------------------------------------------------


def test_code_files_is_empty_without_py(tmp_path):
    assert models.code_files(model(tmp_path / "m")) == []


def test_code_files_lists_root_and_subfolders_relative_and_sorted(tmp_path):
    folder = model(tmp_path / "m")
    for rel in ("sub/deep/zz.py", "modeling.py", "sub/aa.py", "configuration.py"):
        write(folder / rel, "x = 1\n")
    assert models.code_files(folder) == [
        "configuration.py",
        "modeling.py",
        "sub/aa.py",
        "sub/deep/zz.py",
    ]


def test_code_files_ignores_hidden_dirs_and_files(tmp_path):
    folder = model(tmp_path / "m")
    write(folder / ".cache" / "evil.py", "")
    write(folder / ".cache" / "sub" / "pire.py", "")
    write(folder / ".hidden.py", "")
    write(folder / "visible.py", "")
    assert models.code_files(folder) == ["visible.py"]


def test_code_files_follows_folder_links_without_looping(tmp_path):
    folder = model(tmp_path / "m")
    write(folder / "pkg" / "x.py", "")
    os.symlink(folder, folder / "pkg" / "retour")
    outside = write(tmp_path / "ailleurs" / "y.py", "")
    os.symlink(outside.parent, folder / "ext")
    assert models.code_files(folder) == ["ext/y.py", "pkg/x.py"]


# --- has_custom_code -------------------------------------------------------------------------


def test_no_code_means_no_custom_code(tmp_path):
    assert models.has_custom_code(model(tmp_path / "a")) is False


def test_a_py_file_means_custom_code(tmp_path):
    folder = model(tmp_path / "b")
    write(folder / "modeling.py", "")
    assert models.has_custom_code(folder) is True


def test_auto_map_in_config_json_means_custom_code(tmp_path):
    assert models.has_custom_code(model(tmp_path / "c", config=AUTO_MAP)) is True


@pytest.mark.parametrize("name", CONFIG_NAMES)
def test_auto_map_in_any_root_config_means_custom_code(tmp_path, name):
    folder = model(tmp_path / "d")
    write(folder / name, json.dumps({"auto_map": {"AutoX": ["a.B", None]}}))
    assert models.has_custom_code(folder) is True


def test_unreadable_config_without_py_is_not_custom_code(tmp_path):
    assert models.has_custom_code(model(tmp_path / "e", config="{pas du json")) is False


# --- code_digest -----------------------------------------------------------------------------


def test_code_digest_is_sha256_of_sorted_path_and_hash_lines(tmp_path):
    folder = coded(tmp_path, "m")
    rows = sorted(
        [("modeling.py", file_sha(folder / "modeling.py")), ("config.json", file_sha(folder / "config.json"))]
    )
    text = "".join(f"{rel}\t{h}\n" for rel, h in rows)
    assert models.code_digest(folder) == hashlib.sha256(text.encode("utf-8")).hexdigest()


def test_code_digest_is_stable_for_the_same_content(tmp_path):
    first = coded(tmp_path, "a")
    second = coded(tmp_path, "b")
    assert models.code_digest(first) == models.code_digest(first)
    assert models.code_digest(first) == models.code_digest(second)


def test_code_digest_changes_when_a_py_changes(tmp_path):
    folder = coded(tmp_path, "m")
    before = models.code_digest(folder)
    write(folder / "modeling.py", "MODELE = 2\n")
    assert models.code_digest(folder) != before


def test_code_digest_changes_when_a_py_is_added(tmp_path):
    folder = coded(tmp_path, "m")
    before = models.code_digest(folder)
    write(folder / "sub" / "extra.py", "")
    assert models.code_digest(folder) != before


def test_code_digest_changes_when_config_json_changes(tmp_path):
    folder = coded(tmp_path, "m")
    before = models.code_digest(folder)
    write(folder / "config.json", AUTO_MAP)
    assert models.code_digest(folder) != before


def test_code_digest_changes_when_processor_config_appears(tmp_path):
    folder = coded(tmp_path, "m")
    before = models.code_digest(folder)
    write(folder / "processor_config.json", json.dumps({"image_size": 224}))
    assert models.code_digest(folder) != before


def test_code_digest_ignores_weights_and_mode_file(tmp_path):
    folder = coded(tmp_path, "m", mode="gen")
    before = models.code_digest(folder)
    (folder / "model.safetensors").write_bytes(b"y" * 5000)
    write(folder / "mode.txt", "autre")
    assert models.code_digest(folder) == before


# --- registre : fichier, modes, relecture ----------------------------------------------------


def test_consent_writes_the_registry_next_to_config_with_resolved_keys_and_0600(local, tmp_path):
    base, engine, root = local
    coded(root, "code")
    coded(root, "autre")
    for name in ("code", "autre"):
        status, _ = js(base, "POST", "/admin/load", {"model": name, "allow_code": True})
        assert status == 202
        assert engine.wait_loaded(TIMEOUT)
    home = tmp_path / "home"
    approved = home / "trusted-code.json"
    assert os.stat(approved).st_mode & 0o777 == 0o600
    expected = {str((root / name).resolve()): models.code_digest(root / name) for name in ("code", "autre")}
    assert registry(home) == expected
    assert list(registry(home)) == sorted(expected)


def test_without_config_path_nothing_is_written(tmp_path):
    root = tmp_path / "models"
    folder = coded(root, "code")
    engine = Engine(Config(models_dir=root), runner_factory=factory, load_timeout_s=TIMEOUT)
    try:
        engine.load("code", allow_code=True)
        assert engine.wait_loaded(TIMEOUT)
        assert engine.code_trusted(folder) is True
    finally:
        engine.shutdown()
    assert list(tmp_path.rglob("trusted-code.json")) == []


@pytest.mark.parametrize("content", ["{pas du json", "[]", '{"/chemin": 3}', ""])
def test_corrupted_registry_reads_as_empty_without_error(serve, tmp_path, content):
    root = tmp_path / "models"
    folder = coded(root, "code")
    write(tmp_path / "home" / "trusted-code.json", content)
    engine = Engine(
        Config(models_dir=root),
        runner_factory=factory,
        load_timeout_s=TIMEOUT,
        ram_bytes=lambda: BIG_RAM,
        config_path=tmp_path / "home" / "config.json",
    )
    base = serve(engine)
    assert engine.code_trusted(folder) is False
    status, obj = js(base, "POST", "/admin/load", {"model": "code"})
    assert (status, obj["error"]["type"]) == (428, "untrusted_model_code")


def test_a_restarted_engine_rereads_the_registry_from_disk(tmp_path):
    root = tmp_path / "models"
    cfg = tmp_path / "home" / "config.json"
    coded(root, "code")
    first = Engine(Config(models_dir=root), runner_factory=factory, load_timeout_s=TIMEOUT, config_path=cfg)
    try:
        first.load("code", allow_code=True)
        assert first.wait_loaded(TIMEOUT)
    finally:
        first.shutdown()
    second = Engine(Config(models_dir=root), runner_factory=factory, load_timeout_s=TIMEOUT, config_path=cfg)
    try:
        assert second.code_trusted(root / "code") is True
        second.load("code")
        assert second.wait_loaded(TIMEOUT)
        assert second.loaded()
    finally:
        second.shutdown()


# --- consentement et ATTAQUE -----------------------------------------------------------------


def test_attack_forged_folder_with_matching_origin_is_428(local):
    """ATTAQUE : un dossier fabrique, avec un .py et une origine aux empreintes exactes, doit etre refuse."""
    base, engine, root = local
    folder = coded(root, "forge")
    origin(
        folder,
        {"modeling.py": file_sha(folder / "modeling.py"), "config.json": file_sha(folder / "config.json")},
    )
    status, obj = js(base, "POST", "/admin/load", {"model": "forge"})
    assert status == 428
    assert obj["error"]["type"] == "untrusted_model_code"
    assert obj["error"]["files"] == ["modeling.py"]
    assert not engine.loading
    assert state(base)["runner"] == "absent"


def test_model_without_code_loads_without_confirmation(local):
    base, engine, root = local
    model(root / "plain", mode="gen")
    status, _ = js(base, "POST", "/admin/load", {"model": "plain"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["runner"] == "ready"


def test_untrusted_code_is_428_with_the_exact_py_files_and_changes_nothing(local):
    base, engine, root = local
    coded(root, "code")
    write(root / "code" / "sub" / "aa.py", "")
    status, obj = js(base, "POST", "/admin/load", {"model": "code"})
    assert status == 428
    assert obj["error"]["type"] == "untrusted_model_code"
    assert isinstance(obj["error"]["message"], str) and obj["error"]["message"]
    assert obj["error"]["files"] == ["modeling.py", "sub/aa.py"]
    s = state(base)
    assert (s["runner"], s["model"]) == ("absent", None)
    assert not engine.loading
    assert js(base, "GET", "/admin/activity")[1]["events"] == []


def test_allow_code_loads_the_untrusted_model(local):
    base, engine, root = local
    coded(root, "code")
    status, obj = js(base, "POST", "/admin/load", {"model": "code", "allow_code": True})
    assert (status, obj["status"]) == (202, "loading")
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["runner"] == "ready"


def test_consent_follows_the_content_of_the_code(local, tmp_path):
    """allow_code reussi -> inscrit ; rechargement sans allow_code -> 202 ; .py modifie -> 428 ;
    allow_code -> 202 et le registre porte le nouveau digest."""
    base, engine, root = local
    folder = coded(root, "code")
    status, _ = js(base, "POST", "/admin/load", {"model": "code", "allow_code": True})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert js(base, "POST", "/admin/unload")[0] == 200
    status, _ = js(base, "POST", "/admin/load", {"model": "code"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["runner"] == "ready"
    assert js(base, "POST", "/admin/unload")[0] == 200
    write(folder / "modeling.py", "MODELE = 2\n")
    status, obj = js(base, "POST", "/admin/load", {"model": "code"})
    assert (status, obj["error"]["files"]) == (428, ["modeling.py"])
    status, _ = js(base, "POST", "/admin/load", {"model": "code", "allow_code": True})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert registry(tmp_path / "home") == {str(folder.resolve()): models.code_digest(folder)}
    assert engine.code_trusted(folder) is True


def test_failed_load_with_allow_code_registers_nothing(local, tmp_path):
    base, engine, root = local
    coded(root, "casse", mode="die")
    status, _ = js(base, "POST", "/admin/load", {"model": "casse", "allow_code": True})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["error"] is not None
    assert not (tmp_path / "home" / "trusted-code.json").exists()
    status, obj = js(base, "POST", "/admin/load", {"model": "casse"})
    assert (status, obj["error"]["type"]) == (428, "untrusted_model_code")


def test_too_large_and_untrusted_gives_428_first_and_allow_code_type_is_checked(local, ram):
    base, engine, root = local
    coded(root, "gros", weights=2000)
    ram["bytes"] = 1000
    status, obj = js(base, "POST", "/admin/load", {"model": "gros"})
    assert (status, obj["error"]["type"]) == (428, "untrusted_model_code")
    status, obj = js(base, "POST", "/admin/load", {"model": "gros", "allow_code": True})
    assert (status, obj["error"]["type"]) == (422, "model_too_large")
    status, obj = js(base, "POST", "/admin/load", {"model": "gros", "allow_code": "oui"})
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert not engine.loading
    assert state(base)["runner"] == "absent"


# --- scan et /admin/models/local -------------------------------------------------------------


def test_scan_without_callback_trusts_only_code_free_models(tmp_path):
    root = tmp_path / "models"
    code = coded(root, "code")
    model(root / "plain")
    origin(
        code, {"modeling.py": file_sha(code / "modeling.py"), "config.json": file_sha(code / "config.json")}
    )
    items = {item["id"]: item for item in models.scan(root)}
    # Une origine aux bonnes empreintes ne donne aucune confiance.
    assert (items["code"]["custom_code"], items["code"]["trusted"]) == (True, False)
    assert (items["plain"]["custom_code"], items["plain"]["trusted"]) == (False, True)


def test_scan_asks_the_callback_only_for_models_with_code(tmp_path):
    root = tmp_path / "models"
    coded(root, "code")
    model(root / "plain")
    asked: list[str] = []

    def approve(path: Path) -> bool:
        asked.append(path.name)
        return True

    items = {item["id"]: item for item in models.scan(root, trusted=approve)}
    assert asked == ["code"]
    assert (items["code"]["custom_code"], items["code"]["trusted"]) == (True, True)
    assert (items["plain"]["custom_code"], items["plain"]["trusted"]) == (False, True)


def test_local_listing_shows_no_code_untrusted_then_approved(local):
    base, engine, root = local
    model(root / "plain")
    coded(root, "code")

    def listed() -> dict:
        return {item["id"]: item for item in js(base, "GET", "/admin/models/local")[1]["models"]}

    items = listed()
    assert (items["plain"]["custom_code"], items["plain"]["trusted"]) == (False, True)
    assert (items["code"]["custom_code"], items["code"]["trusted"]) == (True, False)
    status, _ = js(base, "POST", "/admin/load", {"model": "code", "allow_code": True})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    items = listed()
    assert (items["code"]["custom_code"], items["code"]["trusted"]) == (True, True)


# --- autoload --------------------------------------------------------------------------------


def test_autoload_of_untrusted_code_sets_error_and_keeps_config_model(tmp_path):
    root = tmp_path / "models"
    cfg = tmp_path / "home" / "config.json"
    coded(root, "code")
    refused = Engine(
        Config(models_dir=root, model="code", autoload=True),
        runner_factory=factory,
        load_timeout_s=TIMEOUT,
        config_path=cfg,
    )
    try:
        refused.startup()
        assert refused.runner is None
        assert refused.error
        assert refused.config.model == "code"
    finally:
        refused.shutdown()

    approver = Engine(
        Config(models_dir=root), runner_factory=factory, load_timeout_s=TIMEOUT, config_path=cfg
    )
    try:
        approver.load("code", allow_code=True)
        assert approver.wait_loaded(TIMEOUT)
    finally:
        approver.shutdown()

    reloaded = Engine(
        Config(models_dir=root, model="code", autoload=True),
        runner_factory=factory,
        load_timeout_s=TIMEOUT,
        config_path=cfg,
    )
    try:
        reloaded.startup()
        assert reloaded.wait_loaded(TIMEOUT)
        assert reloaded.loaded()
        assert reloaded.error is None
    finally:
        reloaded.shutdown()


# --- telechargement de bout en bout ----------------------------------------------------------


def test_download_registers_the_code_then_loads_without_consent_and_a_modified_py_is_428(
    serve, tmp_path, monkeypatch, files_server
):
    served, server_base = files_server
    monkeypatch.setattr(download_mod, "_default_free", lambda path: 100 * GIB)
    root = tmp_path / "models"
    engine = Engine(
        Config(models_dir=root),
        runner_factory=factory,
        load_timeout_s=TIMEOUT,
        ram_bytes=lambda: BIG_RAM,
        config_path=tmp_path / "home" / "config.json",
    )
    base = serve(engine)
    entry = served_entry(
        served,
        server_base,
        "acme-code",
        {
            "config.json": CONFIG_TEXT.encode("utf-8"),
            "model.safetensors": b"x" * 100,
            "mode.txt": b"gen",
            "modeling.py": b"MODELE = 1\n",
        },
    )
    try:
        engine.downloads.start(entry)
        assert engine.downloads.wait(TIMEOUT)
        assert next(s for s in engine.downloads.list() if s["id"] == "acme-code")["state"] == "done"
        assert engine.code_trusted(root / "acme-code") is True
        status, _ = js(base, "POST", "/admin/load", {"model": "acme-code"})
        assert status == 202
        assert engine.wait_loaded(TIMEOUT)
        assert state(base)["runner"] == "ready"
        write(root / "acme-code" / "modeling.py", "MODELE = 2\n")
        status, obj = js(base, "POST", "/admin/load", {"model": "acme-code"})
        assert (status, obj["error"]["files"]) == (428, ["modeling.py"])
    finally:
        engine.downloads.shutdown(TIMEOUT)
        engine.shutdown()


def test_failing_install_callback_puts_the_download_in_error(tmp_path, files_server):
    served, server_base = files_server
    entry = served_entry(
        served,
        server_base,
        "acme-code",
        {
            "config.json": CONFIG_TEXT.encode("utf-8"),
            "model.safetensors": b"x" * 100,
            "modeling.py": b"A = 1\n",
        },
    )

    def refuse(path: Path, item: dict) -> None:
        raise OSError("registre indisponible")

    manager = Downloads(
        tmp_path / "models",
        timeout_s=TIMEOUT,
        chunk_size=64 * 1024,
        free_bytes=lambda path: 100 * GIB,
        on_installed=refuse,
    )
    try:
        manager.start(entry)
        assert manager.wait(TIMEOUT)
        (state_,) = manager.list()
        assert state_["state"] == "error"
        assert "registre indisponible" in state_["error"]
    finally:
        manager.shutdown(TIMEOUT)
