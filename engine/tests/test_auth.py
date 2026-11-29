"""Acces par cle d'API et publication : `/v1/*` exige la cle, `/admin/*` reste en boucle locale.

Serveur reel sur 127.0.0.1, port libre, aucun modele charge (aucun runner ne tourne). Chaque serveur
est arrete a la fin du test. Timeout de 5 s sur chaque requete HTTP.
"""

import base64
import http.client
import ipaddress
import json
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import one.app as app
import one.server as server_module
import pytest
from one import config as cfgmod
from one.app import Engine
from one.config import Config
from one.server import make_server

ENGINE_DIR = Path(__file__).resolve().parents[1]
TIMEOUT = 5
KEY = "cle-de-test-0123456789"  # 22 caracteres
OTHER_KEY = "autre-cle-test-987654"
CHAT = {"model": "x", "messages": [{"role": "user", "content": "bonjour"}]}
ANTHROPIC = {"model": "x", "max_tokens": 8, "messages": [{"role": "user", "content": "bonjour"}]}


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def auth(key: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {key}"}


def call(base: str, method: str, path: str, payload=None, headers=None) -> tuple[int, dict, str]:
    """Requete HTTP reelle, corps lu en entier. Rend (statut, en-tetes en minuscules, corps)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        hdrs = dict(headers or {})
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        seen = {name.lower(): value for name, value in resp.getheaders()}
        return resp.status, seen, resp.read().decode("utf-8")
    finally:
        conn.close()


def js(base: str, method: str, path: str, payload=None, headers=None) -> tuple[int, dict, dict]:
    status, seen, raw = call(base, method, path, payload, headers)
    return status, seen, json.loads(raw)


@pytest.fixture
def config_path(tmp_path) -> Path:
    return tmp_path / "config.json"


@pytest.fixture
def start(tmp_path):
    """Lance un serveur : (engine, base). Port de la configuration = port d'ecoute (pas de redemarrage)."""
    made = []

    def build(api_key=None, cluster_secret=None, config_path=None) -> tuple[Engine, str]:
        port = free_port()
        cfg = Config(
            port=port,
            api_key=api_key,
            cluster_secret=cluster_secret,
            models_dir=tmp_path / "models",
            autoload=False,
        )
        engine = Engine(cfg, config_path=config_path)
        server = make_server(engine, "127.0.0.1", port)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        made.append((server, thread))
        return engine, f"http://127.0.0.1:{port}"

    yield build
    for server, thread in made:
        server.shutdown()
        server.server_close()
        thread.join(timeout=TIMEOUT)


# --- controle d'acces sur /v1/* --------------------------------------------------------------


def test_v1_routes_refuse_a_missing_key_with_401_and_www_authenticate(start):
    _, base = start(api_key=KEY)
    status, seen, obj = js(base, "GET", "/v1/models")
    assert status == 401
    assert seen["www-authenticate"] == "Bearer"
    assert obj["error"]["type"] == "invalid_api_key"
    assert obj["error"]["message"]


def test_a_wrong_key_is_refused_in_both_headers(start):
    _, base = start(api_key=KEY)
    assert call(base, "GET", "/v1/models", headers=auth(OTHER_KEY))[0] == 401
    assert call(base, "GET", "/v1/models", headers={"x-api-key": OTHER_KEY})[0] == 401
    assert call(base, "GET", "/v1/models", headers={"Authorization": f"Bearer {KEY[:-1]}"})[0] == 401


def test_bearer_and_x_api_key_headers_are_accepted(start):
    _, base = start(api_key=KEY)
    status, _, obj = js(base, "GET", "/v1/models", headers=auth(KEY))
    assert (status, obj["object"]) == (200, "list")
    assert call(base, "GET", "/v1/models", headers={"x-api-key": KEY})[0] == 200


def test_basic_auth_with_the_right_key_is_refused(start):
    _, base = start(api_key=KEY)
    token = base64.b64encode(f"user:{KEY}".encode()).decode()
    assert call(base, "GET", "/v1/models", headers={"Authorization": f"Basic {token}"})[0] == 401


def test_health_and_admin_stay_open_without_key(start):
    _, base = start(api_key=KEY)
    assert js(base, "GET", "/health")[0] == 200
    assert js(base, "GET", "/admin/state")[0] == 200


def test_unknown_v1_route_is_401_without_key_and_404_with_key(start):
    _, base = start(api_key=KEY)
    assert js(base, "GET", "/v1/inconnue")[0] == 401
    status, _, obj = js(base, "GET", "/v1/inconnue", headers=auth(KEY))
    assert (status, obj["error"]["type"]) == (404, "not_found")


def test_no_key_configured_means_no_check(start):
    _, base = start()
    assert call(base, "GET", "/v1/models")[0] == 200


def test_401_body_follows_the_route_family(start):
    _, base = start(api_key=KEY)
    _, _, openai = js(base, "POST", "/v1/chat/completions", CHAT)
    assert openai["error"]["type"] == "invalid_api_key"
    _, _, anthropic_body = js(base, "POST", "/v1/messages", ANTHROPIC)
    assert anthropic_body["type"] == "error"
    assert anthropic_body["error"]["type"] == "authentication_error"
    assert anthropic_body["error"]["message"]


def test_key_check_runs_before_the_model_check(start):
    _, base = start(api_key=KEY)
    status, _, _ = js(base, "POST", "/v1/chat/completions", CHAT, auth(KEY))
    assert status == 503
    status, _, obj = js(base, "POST", "/v1/messages", ANTHROPIC, auth(KEY))
    assert (status, obj["type"]) == (503, "error")


def test_the_key_never_appears_in_responses_or_journal(start, config_path):
    _, base = start(api_key=KEY, config_path=config_path)
    raws = [
        call(base, "GET", "/v1/models")[2],
        call(base, "POST", "/v1/messages", ANTHROPIC)[2],
        call(base, "POST", "/v1/chat/completions", CHAT, auth(KEY))[2],
        call(base, "GET", "/admin/config")[2],
        call(base, "GET", "/admin/state")[2],
        call(base, "GET", "/admin/activity")[2],
    ]
    for raw in raws:
        assert KEY not in raw


def test_the_key_is_never_echoed_by_a_config_change(start, config_path):
    _, base = start(api_key=KEY, config_path=config_path)
    raw = call(base, "POST", "/admin/config", {"publish": True})[2]
    assert KEY not in raw
    raw = call(base, "POST", "/admin/config", {"api_key": OTHER_KEY})[2]
    assert KEY not in raw and OTHER_KEY not in raw


# --- POST /admin/config : publication et cle -------------------------------------------------


def test_publish_without_key_is_accepted_and_saved(start, config_path):
    engine, base = start(config_path=config_path)
    status, _, obj = js(base, "POST", "/admin/config", {"publish": True})
    assert (status, obj["published"], obj["api_key_set"]) == (200, True, False)
    assert engine.config.host == "0.0.0.0" and engine.config.api_key is None
    saved = cfgmod.load(config_path)
    assert (saved.host, saved.api_key) == ("0.0.0.0", None)


def test_published_without_key_answers_v1_without_authorization(start, config_path):
    _, base = start(config_path=config_path)
    assert js(base, "POST", "/admin/config", {"publish": True})[0] == 200
    assert js(base, "GET", "/v1/models")[0] == 200


def test_publish_with_a_key_in_the_same_request_is_saved(start, config_path):
    engine, base = start(config_path=config_path)
    status, _, obj = js(base, "POST", "/admin/config", {"publish": True, "api_key": KEY})
    assert status == 200
    assert (obj["published"], obj["api_key_set"]) == (True, True)
    assert "api_key" not in obj and KEY not in json.dumps(obj)
    saved = cfgmod.load(config_path)
    assert (saved.host, saved.api_key) == ("0.0.0.0", KEY)


def test_clearing_the_key_on_a_published_server_is_accepted(start, config_path):
    engine, base = start(api_key=KEY, config_path=config_path)
    assert js(base, "POST", "/admin/config", {"publish": True})[0] == 200
    status, _, obj = js(base, "POST", "/admin/config", {"api_key": None})
    assert (status, obj["published"], obj["api_key_set"]) == (200, True, False)
    assert engine.config.api_key is None
    saved = cfgmod.load(config_path)
    assert (saved.host, saved.api_key) == ("0.0.0.0", None)
    assert js(base, "GET", "/v1/models")[0] == 200


def test_a_pasted_key_is_stored_without_its_edge_spaces(start, config_path):
    engine, base = start(config_path=config_path)
    status, _, obj = js(base, "POST", "/admin/config", {"api_key": "  abc  "})
    assert (status, obj["api_key_set"]) == (200, True)
    assert engine.config.api_key == "abc"
    assert cfgmod.load(config_path).api_key == "abc"
    assert "abc" not in json.dumps(obj)


def test_a_short_pasted_key_is_accepted_and_guards_v1(start, config_path):
    _, base = start(config_path=config_path)
    assert js(base, "POST", "/admin/config", {"publish": True, "api_key": "abc"})[0] == 200
    assert js(base, "GET", "/v1/models")[0] == 401
    assert js(base, "GET", "/v1/models", headers=auth("abc"))[0] == 200


@pytest.mark.parametrize("value", ["", "   "])
def test_a_blank_pasted_key_is_refused_and_changes_nothing(start, config_path, value):
    engine, base = start(api_key=KEY, config_path=config_path)
    status, _, obj = js(base, "POST", "/admin/config", {"api_key": value})
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert obj["error"]["message"] == "api_key : une chaîne non vide, ou null"
    assert engine.config.api_key == KEY
    assert not config_path.exists()


def test_unpublish_then_clear_the_key_is_allowed(start, config_path):
    engine, base = start(api_key=KEY, config_path=config_path)
    assert js(base, "POST", "/admin/config", {"publish": True})[0] == 200
    status, _, obj = js(base, "POST", "/admin/config", {"publish": False})
    assert (status, obj["published"]) == (200, False)
    status, _, obj = js(base, "POST", "/admin/config", {"api_key": None})
    assert (status, obj["api_key_set"]) == (200, False)
    saved = cfgmod.load(config_path)
    assert (saved.host, saved.api_key) == ("127.0.0.1", None)


def test_invalid_bodies_change_nothing(start, config_path):
    engine, base = start(config_path=config_path)
    bad = [
        {"api_key": ""},
        {"api_key": "   "},
        {"api_key": 42},
        {"publish": "oui"},
        {"autoload": "oui"},
        {"port": 1},
        {},
        {"publish": True, "api_key": ""},
        {"autoload": "oui", "publish": True},
    ]
    for body in bad:
        status, _, obj = js(base, "POST", "/admin/config", body)
        assert (status, obj["error"]["type"]) == (400, "invalid_request_error"), body
    assert (engine.config.host, engine.config.autoload, engine.config.api_key) == ("127.0.0.1", False, None)
    assert not config_path.exists()


def test_a_valid_autoload_change_in_the_same_request_as_a_key(start, config_path):
    engine, base = start(config_path=config_path)
    status, _, obj = js(base, "POST", "/admin/config", {"autoload": True, "publish": True, "api_key": KEY})
    assert (status, obj["autoload"], obj["published"]) == (200, True, True)
    saved = cfgmod.load(config_path)
    assert (saved.autoload, saved.host, saved.api_key) == (True, "0.0.0.0", KEY)


def test_get_config_reports_the_key_flag_without_the_key(start, config_path):
    _, base = start(api_key=KEY, config_path=config_path)
    status, _, raw = call(base, "GET", "/admin/config")
    obj = json.loads(raw)
    assert (status, obj["api_key_set"], obj["published"]) == (200, True, False)
    assert KEY not in raw


# --- /admin/state : restart_required et endpoint ---------------------------------------------


def test_restart_required_follows_publication_and_endpoint_stays_local(start, config_path):
    engine, base = start(api_key=KEY, config_path=config_path)
    port = urlsplit(base).port
    _, _, state = js(base, "GET", "/admin/state")
    assert state["restart_required"] is False
    assert state["endpoint"] == f"http://127.0.0.1:{port}/v1"

    assert js(base, "POST", "/admin/config", {"publish": True})[0] == 200
    _, _, state = js(base, "GET", "/admin/state")
    assert state["restart_required"] is True
    assert state["endpoint"] == f"http://127.0.0.1:{port}/v1"


def test_published_endpoint_uses_the_local_ip(monkeypatch):
    engine = Engine(Config(host="0.0.0.0", api_key=KEY))
    engine.listen_host = "0.0.0.0"
    engine.listen_port = 8686
    monkeypatch.setattr(app, "local_ip", lambda: "10.1.2.3")
    assert engine.endpoint() == "http://10.1.2.3:8686/v1"
    assert engine.state()["endpoint"] == "http://10.1.2.3:8686/v1"


def test_without_server_endpoint_is_none_and_no_restart_is_needed():
    engine = Engine(Config(host="0.0.0.0"))
    assert engine.endpoint() is None
    assert engine.restart_required() is False
    assert engine.state()["endpoint"] is None


def test_local_ip_is_an_ipv4_address():
    assert isinstance(ipaddress.IPv4Address(app.local_ip()), ipaddress.IPv4Address)


def test_local_ip_falls_back_to_loopback_without_a_route(monkeypatch):
    def no_socket(*args, **kwargs):
        raise OSError("pas de reseau")

    monkeypatch.setattr(app.socket, "socket", no_socket)
    assert app.local_ip() == "127.0.0.1"


# --- main : refus d'ecouter sans secret, demarrage avec une cle -------------------------------


def run_main(home: Path, *args: str) -> subprocess.Popen:
    env = {**os.environ, "ODYSSAI_ONE_HOME": str(home), "PYTHONPATH": str(ENGINE_DIR)}
    return subprocess.Popen(
        [sys.executable, "-m", "one.server", *args],
        cwd=ENGINE_DIR,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def test_main_listens_on_the_network_without_any_key(tmp_path, monkeypatch):
    """Plus de refus sans cle : `main` cree le serveur sur 0.0.0.0. Pas de vrai serveur : `make_server`
    et `serve_forever` sont remplaces, `serve_forever` interrompt aussitot comme un Ctrl-C."""
    home = tmp_path / "home"
    home.mkdir()
    (home / "config.json").write_text(json.dumps({"models_dir": str(tmp_path / "models")}), encoding="utf-8")
    monkeypatch.setenv("ODYSSAI_ONE_HOME", str(home))
    listened = []

    class Stub:
        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            pass

    def stub_make_server(engine, host, port):
        listened.append((host, port, engine.config.api_key))
        return Stub()

    monkeypatch.setattr(server_module, "make_server", stub_make_server)
    assert server_module.main(["--host", "0.0.0.0", "--port", "48123"]) == 0
    assert listened == [("0.0.0.0", 48123, None)]


def test_main_starts_on_the_network_when_the_config_has_a_key(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    port = free_port()
    (home / "config.json").write_text(
        json.dumps({"api_key": KEY, "models_dir": str(tmp_path / "models")}), encoding="utf-8"
    )
    proc = run_main(home, "--host", "0.0.0.0", "--port", str(port))
    base = f"http://127.0.0.1:{port}"
    try:
        deadline = time.monotonic() + TIMEOUT
        healthy = False
        while time.monotonic() < deadline and not healthy:
            if proc.poll() is not None:
                break
            try:
                healthy = js(base, "GET", "/health")[0] == 200
            except (OSError, http.client.HTTPException):
                time.sleep(0.05)
        assert healthy, f"serveur non demarre : {proc.poll()}"
        assert js(base, "GET", "/v1/models")[0] == 401
        assert js(base, "GET", "/v1/models", headers=auth(KEY))[0] == 200
    finally:
        proc.terminate()
        try:
            proc.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()


def test_a_port_given_on_the_command_line_does_not_ask_for_a_restart():
    """Le serveur lance avec `--port` ecoute ailleurs que `config.port` sans que rien n'ait change."""
    engine = Engine(Config())
    engine.bound("127.0.0.1", 48688)
    assert engine.restart_required() is False
    engine.config.host = "0.0.0.0"
    assert engine.restart_required() is True


def test_the_app_can_read_and_renew_the_api_key_on_loopback(start, config_path, monkeypatch):
    engine, base = start(config_path=config_path)
    assert js(base, "GET", "/admin/api-key")[2] == {"api_key": None}

    status, _, made = js(base, "POST", "/admin/api-key", {})
    key = made["api_key"]
    assert status == 200 and len(key) >= 32
    assert js(base, "GET", "/admin/api-key")[2] == {"api_key": key}
    assert cfgmod.load(config_path).api_key == key
    assert js(base, "GET", "/v1/models")[0] == 401
    assert js(base, "GET", "/v1/models", headers=auth(key))[0] == 200

    renewed = js(base, "POST", "/admin/api-key", {})[2]["api_key"]
    assert renewed != key
    assert js(base, "GET", "/v1/models", headers=auth(key))[0] == 401

    monkeypatch.setattr(server_module, "_is_loopback", lambda host: False)
    assert js(base, "GET", "/admin/api-key")[0] == 403
    assert js(base, "POST", "/admin/api-key", {})[0] == 403
