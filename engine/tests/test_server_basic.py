import json
import os
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import pytest
from one import VERSION, sysinfo
from one.app import Engine
from one.config import Config
from one.server import make_server

ENGINE_DIR = Path(__file__).resolve().parents[1]
MODEL_ID = "qwen3-0.6b"
TIMEOUT = 5


def _fake_runner() -> SimpleNamespace:
    """Fake runner: the fields the Engine reads, without a process."""
    return SimpleNamespace(state="ready", queue_depth=2, last_tps=41.5, batch=False)


def _call(url: str, method: str = "GET", body: bytes | None = None):
    req = urllib.request.Request(url, data=body, method=method)
    try:
        resp = urllib.request.urlopen(req, timeout=5)
    except urllib.error.HTTPError as err:
        resp = err
    with resp:
        return resp.getcode(), resp.headers, resp.read()


def _json(url: str, method: str = "GET", body: bytes | None = None):
    status, headers, raw = _call(url, method, body)
    assert headers["Content-Type"] == "application/json; charset=utf-8"
    assert int(headers["Content-Length"]) == len(raw)
    return status, json.loads(raw.decode("utf-8"))


@pytest.fixture
def start_server():
    servers = []

    def start(engine: Engine) -> str:
        server = make_server(engine, "127.0.0.1", 0)
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_health(start_server):
    base = start_server(Engine(Config()))
    assert _json(base + "/health") == (200, {"status": "ok", "version": VERSION, "build": None})


def test_status_without_model(start_server):
    """`/v1/status`: the state useful to a remote dashboard, without cluster or address."""
    base = start_server(Engine(Config()))
    status, body = _json(base + "/v1/status")
    assert status == 200
    assert body["version"] == VERSION and body["build"] is None
    assert body["runner"] == "absent" and body["model"] is None and body["queue"] == 0
    assert body["uptime_s"] >= 0
    assert body["memory"] is None or body["memory"]["used_bytes"] <= body["memory"]["total_bytes"]
    assert body["targets"] == [] and body["role"] in ("master", "replica")
    assert not {"cluster", "endpoint"} & set(body)


def test_status_with_loaded_model(start_server):
    engine = Engine(Config(), runner=_fake_runner(), model_id=MODEL_ID)
    status, body = _json(start_server(engine) + "/v1/status")
    assert status == 200 and body["model"] == MODEL_ID and body["runner"] in ("ready", "busy")


def test_vm_stat_parsing():
    text = (
        "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n"
        "Pages free:                               100.\n"
        "Pages active:                             10.\n"
        "Pages wired down:                         20.\n"
        "Pages occupied by compressor:             30.\n"
    )
    assert sysinfo.parse_vm_stat(text) == 60 * 16384
    assert sysinfo.parse_vm_stat("rien") is None


def test_models_without_runner_is_empty(start_server):
    base = start_server(Engine(Config()))
    assert _json(base + "/v1/models") == (200, {"object": "list", "data": []})


def test_models_with_loaded_model(start_server):
    engine = Engine(Config(), runner=_fake_runner(), model_id=MODEL_ID)
    base = start_server(engine)
    assert _json(base + "/v1/models") == (
        200,
        {
            "object": "list",
            "data": [
                {
                    "id": MODEL_ID,
                    "object": "model",
                    "owned_by": "odyssai-one",
                    "vision": False,
                    "audio": False,
                }
            ],
        },
    )


def test_admin_state_without_runner(start_server):
    base = start_server(Engine(Config()))
    expected = {
        "version": VERSION,
        "mode": "normal",
        "server": "running",
        "runner": "absent",
        "kind": None,
        "model": None,
        "vision": False,
        "audio": False,
        "queue": 0,
        "slots": 1,
        "tps": None,
        "error": None,
        "cluster": "",
        "role": "replica",
        "targets": [],
        "drafter": None,
        "attribution": None,
        "embeddings": None,
        "batch": False,
        "activity": {"active": 0, "waiting": 0, "prefill": None, "decode_tokens": 0, "tps": None},
    }
    status, state = _json(base + "/admin/state")
    # restart_required and endpoint: covered in test_auth.py.
    state.pop("restart_required")
    state.pop("endpoint")
    assert (status, state) == (200, expected)


def test_admin_state_with_runner_and_error(start_server):
    engine = Engine(Config(), runner=_fake_runner(), model_id=MODEL_ID)
    engine.error = "x"
    base = start_server(engine)
    expected = {
        "version": VERSION,
        "mode": "normal",
        "server": "running",
        "runner": "ready",
        "kind": "chat",
        "model": MODEL_ID,
        "vision": False,
        "audio": False,
        "queue": 2,
        "slots": 1,
        "tps": 41.5,
        "error": "x",
        "cluster": "",
        "role": "replica",
        "targets": [],
        "drafter": None,
        "attribution": None,
        "embeddings": None,
        "batch": False,
        "activity": {"active": 0, "waiting": 0, "prefill": None, "decode_tokens": 0, "tps": None},
    }
    status, state = _json(base + "/admin/state")
    # restart_required and endpoint: covered in test_auth.py.
    state.pop("restart_required")
    state.pop("endpoint")
    assert (status, state) == (200, expected)


@pytest.mark.parametrize(
    ("method", "body"),
    [("GET", None), ("POST", b'{"a": 1}'), ("PUT", None), ("DELETE", None)],
)
def test_unknown_route_is_404(start_server, method, body):
    base = start_server(Engine(Config()))
    status, payload = _json(base + "/inconnue", method, body)
    assert status == 404
    assert payload["error"]["type"] == "not_found"


def test_post_invalid_json_is_400(start_server):
    base = start_server(Engine(Config()))
    status, payload = _json(base + "/v1/models", "POST", b"{not json")
    assert status == 400
    assert payload["error"]["type"] == "invalid_request_error"


def test_post_non_object_json_is_400(start_server):
    base = start_server(Engine(Config()))
    status, payload = _json(base + "/v1/models", "POST", b"[1,2]")
    assert status == 400
    assert payload["error"]["type"] == "invalid_request_error"


def test_query_string_ignored_for_routing(start_server):
    base = start_server(Engine(Config()))
    assert _json(base + "/health?x=1")[0] == 200


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_main_serves_health_until_terminated(tmp_path):
    port = _free_port()
    env = {**os.environ, "PYTHONPATH": str(ENGINE_DIR), "ODYSSAI_ONE_HOME": str(tmp_path)}
    log_path = tmp_path / "server.log"
    with log_path.open("w", encoding="utf-8") as log:
        proc = subprocess.Popen(
            [sys.executable, "-m", "one.server", "--port", str(port), "--host", "127.0.0.1"],
            cwd=ENGINE_DIR,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    try:
        deadline = time.monotonic() + 5
        result = None
        while result is None:
            if proc.poll() is not None:
                pytest.fail(f"main a quitte (code {proc.returncode}) :\n{_read(log_path)}")
            if time.monotonic() >= deadline:
                pytest.fail(f"no /health within 5 s:\n{_read(log_path)}")
            try:
                result = _json(f"http://127.0.0.1:{port}/health")
            except OSError:
                time.sleep(0.05)
        assert result == (200, {"status": "ok", "version": VERSION, "build": None})
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_the_listening_loop_never_launches_a_connection_thread_itself(serve, monkeypatch):
    """Starting a thread returns immediately: done in the listening loop, the system queue overflows (#57)."""
    callers = []
    launch = socketserver.ThreadingMixIn.process_request

    def recorded(self, request, client_address):
        callers.append(threading.current_thread().name)
        launch(self, request, client_address)

    monkeypatch.setattr(socketserver.ThreadingMixIn, "process_request", recorded)
    base = serve(Engine(Config()))
    for _ in range(3):
        with urllib.request.urlopen(base + "/health", timeout=TIMEOUT) as resp:
            assert resp.status == 200
    assert callers == ["one-launch"] * 3


def test_sixty_connections_open_at_once_are_all_served(serve):
    """Well beyond the library's default queue (5): no connection refused or silent."""
    port = urlsplit(serve(Engine(Config()))).port
    socks = [socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT) for _ in range(60)]
    try:
        for sock in socks:
            sock.sendall(b"GET /health HTTP/1.0\r\n\r\n")
        assert all(sock.recv(64).startswith(b"HTTP/1.0 200") for sock in socks)
    finally:
        for sock in socks:
            sock.close()


def test_closing_the_server_ends_its_launch_thread():
    server = make_server(Engine(Config()), "127.0.0.1", 0)
    assert server._launcher.is_alive()
    server.server_close()
    server._launcher.join(TIMEOUT)
    assert not server._launcher.is_alive()
