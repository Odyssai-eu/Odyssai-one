"""Autoload : le modele charge est retenu dans la configuration, et recharge au demarrage si activé.

Faux runner comme dans `test_models.py` (mode dans `mode.txt`). `config_path` est dans `tmp_path`.
Aucun test ne charge un vrai modele ni n'ecrit hors de `tmp_path`. Chaque moteur est arrete a la fin.
"""

import http.client
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import one.server as server
import pytest
from one import config as cfgmod
from one.app import Engine
from one.config import Config
from one.supervisor import Runner

ENGINE_DIR = Path(__file__).resolve().parents[1]
FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
BIG_RAM = 10**12
CONFIG_TEXT = json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})


def model(folder: Path, mode: str = "gen") -> Path:
    """Dossier de modele factice ; `mode` dit au faux runner comment se comporter."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(CONFIG_TEXT, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * 100)
    (folder / "mode.txt").write_text(mode, encoding="utf-8")
    return folder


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


@pytest.fixture
def root(tmp_path) -> Path:
    return tmp_path / "models"


@pytest.fixture
def config_path(tmp_path) -> Path:
    return tmp_path / "config.json"


@pytest.fixture
def engines():
    """Fabrique de moteurs sur le faux runner. Chacun est arrete a la fin du test."""
    made: list[Engine] = []

    def build(config: Config, config_path: Path | None = None, ram: int = BIG_RAM) -> Engine:
        engine = Engine(
            config,
            runner_factory=factory,
            load_timeout_s=TIMEOUT,
            ram_bytes=lambda: ram,
            config_path=config_path,
        )
        made.append(engine)
        return engine

    yield build
    for engine in made:
        engine.shutdown()


# --- demarrage -------------------------------------------------------------------------------


def test_autoload_on_loads_the_saved_model_at_startup(engines, serve, root):
    model(root / "qwen")
    engine = engines(Config(models_dir=root, autoload=True, model="qwen"))
    engine.startup()
    assert engine.wait_loaded(TIMEOUT)
    base = serve(engine)
    status, obj = js(base, "GET", "/admin/state")
    assert (status, obj["runner"], obj["model"], obj["error"]) == (200, "ready", "qwen", None)


def test_autoload_off_loads_nothing_even_with_a_saved_model(engines, root):
    model(root / "qwen")
    engine = engines(Config(models_dir=root, autoload=False, model="qwen"))
    engine.startup()
    assert engine.wait_loaded(TIMEOUT)
    assert engine.runner is None
    assert engine.state()["runner"] == "absent"


def test_autoload_on_without_saved_model_loads_nothing(engines, root):
    model(root / "qwen")
    engine = engines(Config(models_dir=root, autoload=True, model=None))
    engine.startup()
    assert engine.wait_loaded(TIMEOUT)
    assert engine.runner is None
    assert engine.state()["runner"] == "absent"


def test_vanished_model_is_an_error_not_a_crash(engines, root, config_path):
    root.mkdir()
    cfgmod.save(Config(models_dir=root, autoload=True, model="disparu"), config_path)
    engine = engines(cfgmod.load(config_path), config_path=config_path)
    engine.startup()
    assert engine.wait_loaded(TIMEOUT)
    s = engine.state()
    assert s["runner"] == "absent"
    assert isinstance(s["error"], str) and s["error"]
    (event,) = [e for e in engine.activity.since() if e["kind"] == "error"]
    assert event["detail"]["message"] == s["error"]
    assert engine.config.model == "disparu"
    assert cfgmod.load(config_path).model == "disparu"


def test_too_large_model_at_startup_is_an_error_and_keeps_the_saved_model(engines, root, config_path):
    model(root / "gros", mode="gen")
    cfgmod.save(Config(models_dir=root, autoload=True, model="gros"), config_path)
    engine = engines(cfgmod.load(config_path), config_path=config_path, ram=10)
    engine.startup()
    assert engine.wait_loaded(TIMEOUT)
    assert engine.runner is None
    assert engine.state()["error"]
    assert engine.config.model == "gros"
    assert cfgmod.load(config_path).model == "gros"


# --- persistance -----------------------------------------------------------------------------


def test_successful_load_is_saved(engines, root, config_path):
    model(root / "qwen")
    engine = engines(Config(models_dir=root), config_path=config_path)
    engine.load("qwen")
    assert engine.wait_loaded(TIMEOUT)
    assert engine.state()["runner"] == "ready"
    assert cfgmod.load(config_path).model == "qwen"


def test_unload_saves_no_model(engines, root, config_path):
    model(root / "qwen")
    engine = engines(Config(models_dir=root), config_path=config_path)
    engine.load("qwen")
    assert engine.wait_loaded(TIMEOUT)
    engine.unload()
    assert engine.config.model is None
    assert cfgmod.load(config_path).model is None


def test_failed_load_keeps_the_previously_saved_model(engines, root, config_path):
    model(root / "qwen")
    model(root / "bad", mode="die")
    engine = engines(Config(models_dir=root), config_path=config_path)
    engine.load("qwen")
    assert engine.wait_loaded(TIMEOUT)
    engine.load("bad")
    assert engine.wait_loaded(TIMEOUT)
    assert engine.state()["runner"] == "error"
    assert engine.config.model == "qwen"
    assert cfgmod.load(config_path).model == "qwen"


def test_restart_reloads_the_same_model(engines, root, config_path):
    model(root / "qwen")
    first = engines(Config(models_dir=root, autoload=True), config_path=config_path)
    first.load("qwen")
    assert first.wait_loaded(TIMEOUT)
    first.shutdown()

    second = engines(cfgmod.load(config_path), config_path=config_path)
    second.startup()
    assert second.wait_loaded(TIMEOUT)
    s = second.state()
    assert (s["runner"], s["model"], s["error"]) == ("ready", "qwen", None)


def test_without_config_path_nothing_is_written(engines, root, tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("ODYSSAI_ONE_HOME", str(home))
    model(root / "qwen")
    before = sorted(tmp_path.rglob("*"))
    engine = engines(Config(models_dir=root))
    engine.load("qwen")
    assert engine.wait_loaded(TIMEOUT)
    engine.unload()
    assert engine.config.model is None
    assert sorted(tmp_path.rglob("*")) == before
    assert list(home.iterdir()) == []


# --- HTTP : /admin/config --------------------------------------------------------------------


def test_get_config_hides_the_secrets(engines, serve, root, config_path):
    cfg = Config(models_dir=root, api_key="cle-test-api", cluster_secret="secret-test-grappe", model="qwen")
    base = serve(engines(cfg, config_path=config_path))
    status, _, raw = call(base, "GET", "/admin/config")
    assert status == 200
    assert "cle-test-api" not in raw and "secret-test-grappe" not in raw
    obj = json.loads(raw)
    assert "api_key" not in obj and "cluster_secret" not in obj
    assert {"autoload", "model", "mode", "port", "host", "models_dir"} <= set(obj)
    assert (obj["model"], obj["models_dir"]) == ("qwen", str(root))


def test_post_config_sets_autoload_and_persists_it(engines, serve, root, config_path):
    base = serve(engines(Config(models_dir=root), config_path=config_path))
    status, obj = js(base, "POST", "/admin/config", {"autoload": True})
    assert status == 200
    assert obj["autoload"] is True
    assert js(base, "GET", "/admin/config")[1]["autoload"] is True
    assert cfgmod.load(config_path).autoload is True


def test_post_config_refuses_bad_bodies_and_changes_nothing(engines, serve, root, config_path):
    engine = engines(Config(models_dir=root, autoload=False), config_path=config_path)
    base = serve(engine)

    status, obj = js(base, "POST", "/admin/config", {"autoload": "yes"})
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")

    status, obj = js(base, "POST", "/admin/config", {})
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")

    status, obj = js(base, "POST", "/admin/config", {"autoload": True, "port": 1})
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert "port" in obj["error"]["message"]

    current = js(base, "GET", "/admin/config")[1]
    assert (current["autoload"], current["port"]) == (False, 8686)
    assert not config_path.exists()


def test_config_is_refused_outside_loopback(engines, serve, root, monkeypatch):
    engine = engines(Config(models_dir=root, autoload=False))
    base = serve(engine)
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    assert js(base, "GET", "/admin/config")[0] == 403
    status, obj = js(base, "POST", "/admin/config", {"autoload": True})
    assert (status, obj["error"]["type"]) == (403, "forbidden")
    assert engine.config.autoload is False


# --- main : le serveur demarre meme si le modele a disparu ---------------------------------


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_main_starts_when_the_saved_model_is_gone(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    port = free_port()
    (home / "config.json").write_text(
        json.dumps(
            {
                "autoload": True,
                "model": "disparu",
                "port": port,
                "host": "127.0.0.1",
                "models_dir": str(tmp_path / "models"),
            }
        ),
        encoding="utf-8",
    )
    env = {**os.environ, "ODYSSAI_ONE_HOME": str(home), "PYTHONPATH": str(ENGINE_DIR)}
    proc = subprocess.Popen(
        [sys.executable, "-m", "one.server"],
        cwd=ENGINE_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + TIMEOUT
        healthy = False
        while time.monotonic() < deadline and not healthy:
            if proc.poll() is not None:
                break
            try:
                healthy = js(base, "GET", "/health")[0] == 200
            except OSError:
                time.sleep(0.05)
        assert healthy, f"serveur non demarre : {proc.poll()}"
        status, obj = js(base, "GET", "/admin/state")
        assert status == 200
        assert obj["runner"] == "absent"
        assert isinstance(obj["error"], str) and obj["error"]
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
