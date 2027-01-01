"""Relay of the decision routes: `POST /v1/systemone` and `POST /v1/evaluate` to the decision server.

The Odyssai-one server is real (127.0.0.1, free port); the decision server is the fake
`fake_decision_serve.py`, launched by a real `DecisionServer`. No model is loaded. Each HTTP request
has a 10 s timeout, each wait is bounded, and each test stops its processes.
"""

import http.client
import json
import socket
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one.app import Engine
from one.config import Config
from one.decision import DecisionServer

TESTS = Path(__file__).resolve().parent
FAKE_DECISION = TESTS / "fake_decision_serve.py"
TIMEOUT = 10
KEY = "test-key-0123456789"
MESSAGES = [{"role": "user", "content": "hello"}]
MAX_BODY = 32 * 1024 * 1024


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def send(
    base: str, method: str, path: str, body: bytes | None = None, headers=None
) -> tuple[int, str, bytes]:
    """A raw HTTP request: (status, Content-Type, body byte for byte)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        sent = dict(headers or {})
        if body is not None:
            sent.setdefault("Content-Type", "application/json")
        conn.request(method, path, body=body, headers=sent)
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read()
    finally:
        conn.close()


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    status, _, raw = send(base, method, path, body)
    return status, json.loads(raw)


def events(base: str, *kinds: str) -> list[dict]:
    """Journal events, filtered by kind, in order."""
    listed = js(base, "GET", "/admin/activity")[1]["events"]
    return [event for event in listed if event["kind"] in kinds]


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} not reached in {TIMEOUT} s")


def start_decision(tmp_path: Path, name: str = "dec-x") -> DecisionServer:
    """Decision server ready, on the fake. Stopped by `Engine.shutdown`."""
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "mode.txt").write_text("ok", encoding="utf-8")
    srv = DecisionServer(sys.executable, str(folder), free_port(), name, script=FAKE_DECISION)
    srv.start(TIMEOUT)
    return srv


@pytest.fixture
def build(serve):
    """`build(mode=..., runner=..., model_id=..., **config)`: (engine, base). Engines stopped at the end."""
    engines: list[Engine] = []

    def make(mode: str = "decision", runner=None, model_id: str | None = None, **config):
        engine = Engine(Config(mode=mode, **config), runner=runner, model_id=model_id)
        engines.append(engine)
        return engine, serve(engine)

    yield make
    for engine in engines:
        engine.shutdown()


@pytest.fixture
def ready(build, tmp_path):
    """Engine in decision mode, decision server ready. Returns (engine, base)."""

    def make(**config):
        return build(runner=start_decision(tmp_path), model_id="dec-x", **config)

    return make


# --- relay ----------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_relay_copies_status_type_and_body_byte_for_byte(ready, path):
    engine, base = ready()
    raw = b'{ "b" :  2,\n\t"a":[1, 2 ,3],   "echo_raw" : true }'
    direct = send(engine.runner.base_url, "POST", path, raw)
    relayed = send(base, "POST", path, raw)
    assert relayed == direct
    assert relayed[0] == 200 and relayed[1].startswith("application/json")
    # The fake returns the body it received: it must be exactly the one sent.
    assert json.loads(relayed[2])["echo_raw"] == raw.decode("utf-8")


def test_upstream_client_errors_and_unavailable_are_copied_as_is(ready):
    _, base = ready()
    for code in (422, 503):
        status, ctype, raw = send(base, "POST", "/v1/systemone", json.dumps({"fail": code}).encode())
        assert status == code
        assert ctype.startswith("application/json")
        assert json.loads(raw) == {"error": "refused by fake"}


def test_upstream_non_json_body_is_copied_with_its_content_type(ready):
    _, base = ready()
    assert send(base, "POST", "/v1/evaluate", b'{"raw": true}') == (200, "text/plain", b"plain text")


def test_dead_decision_server_with_ready_state_is_502(build, tmp_path):
    srv = start_decision(tmp_path)
    _, base = build(runner=srv, model_id="dec-x")
    srv._proc.kill()
    srv._proc.wait(timeout=TIMEOUT)
    for thread in srv._threads:
        thread.join(timeout=TIMEOUT)  # the monitor may have set the state to `error`: we replay the window
    srv.state = "ready"  # state still `ready` while the process is dead
    status, obj = js(base, "POST", "/v1/systemone", {"q": 1})
    assert (status, obj["error"]["type"]) == (502, "decision_unreachable")


# --- outside decision mode, decision mode without model ---------------------------------------


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_normal_mode_without_model_refuses_decision_routes(build, path):
    _, base = build(mode="normal")
    status, obj = js(base, "POST", path, {"q": 1})
    assert (status, obj["error"]["type"]) == (400, "not_in_decision_mode")


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_normal_mode_with_generation_model_refuses_decision_routes(build, runner, path):
    _, base = build(mode="normal", runner=runner, model_id="fake-model")
    status, obj = js(base, "POST", path, {"q": 1})
    assert (status, obj["error"]["type"]) == (400, "not_in_decision_mode")


def test_decision_mode_without_model_is_503_on_systemone(build):
    _, base = build()
    status, obj = js(base, "POST", "/v1/systemone", {"q": 1})
    assert (status, obj["error"]["type"]) == (503, "no_model_loaded")


def test_decision_mode_without_model_refuses_chat_as_decision_model(build):
    _, base = build()
    status, obj = js(base, "POST", "/v1/chat/completions", {"model": "x", "messages": MESSAGES})
    assert (status, obj["error"]["type"]) == (400, "decision_model")
    assert "/v1/systemone" in obj["error"]["message"]


def test_decision_mode_without_model_refuses_messages_in_anthropic_format(build):
    _, base = build()
    status, obj = js(base, "POST", "/v1/messages", {"model": "x", "messages": MESSAGES, "max_tokens": 16})
    assert status == 400
    assert obj["type"] == "error" and obj["error"]["type"] == "invalid_request_error"
    assert "/v1/systemone" in obj["error"]["message"]


# --- stop and start --------------------------------------------------------------------------


def test_stop_refuses_then_start_serves_again(ready):
    _, base = ready()
    assert js(base, "POST", "/admin/stop") == (200, {"server": "stopped"})
    status, obj = js(base, "POST", "/v1/systemone", {"q": 1})
    assert (status, obj["error"]["type"]) == (503, "server_stopped")
    assert js(base, "POST", "/admin/start") == (200, {"server": "running"})
    status, _, _ = send(base, "POST", "/v1/systemone", b'{"q": 1}')
    assert status == 200


# --- API key ------------------------------------------------------------------------------------


def test_api_key_applies_to_decision_routes(ready):
    _, base = ready(api_key=KEY)
    body = b'{"q": 1}'
    status, _, raw = send(base, "POST", "/v1/systemone", body)
    assert status == 401
    assert json.loads(raw)["error"]["type"] == "invalid_api_key"
    bearer = send(base, "POST", "/v1/systemone", body, {"Authorization": f"Bearer {KEY}"})
    assert bearer[0] == 200
    header = send(base, "POST", "/v1/evaluate", body, {"x-api-key": KEY})
    assert header[0] == 200


# --- body and method ----------------------------------------------------------------------------


def test_invalid_json_is_400_and_never_reaches_the_decision_server(ready):
    engine, base = ready()
    status, _, raw = send(base, "POST", "/v1/systemone", b"{not json")
    assert status == 400
    assert json.loads(raw)["error"]["type"] == "invalid_request_error"
    assert events(base, "request") == []


def test_body_over_32_mib_is_413(ready):
    _, base = ready()
    body = b'{"x": "' + b"a" * MAX_BODY + b'"}'
    status, _, raw = send(base, "POST", "/v1/systemone", body)
    assert status == 413
    assert json.loads(raw)["error"]["type"] == "payload_too_large"
    assert events(base, "request") == []


def test_get_on_a_decision_route_is_404(ready):
    _, base = ready()
    status, _, raw = send(base, "GET", "/v1/systemone")
    assert status == 404
    assert json.loads(raw)["error"]["type"] == "not_found"


# --- journal and queue --------------------------------------------------------------------------


def test_journal_request_then_done_with_same_id_path_and_status(ready):
    _, base = ready()
    assert send(base, "POST", "/v1/evaluate", b'{"q": 1}')[0] == 200
    request, done = events(base, "request", "done")
    assert request["kind"] == "request" and done["kind"] == "done"
    assert request["detail"]["id"] == done["detail"]["id"]
    assert request["detail"]["id"].startswith("dec-")
    assert request["detail"]["path"] == done["detail"]["path"] == "/v1/evaluate"
    assert done["detail"]["status"] == 200


def test_journal_request_then_error_on_502(build, tmp_path):
    srv = start_decision(tmp_path)
    _, base = build(runner=srv, model_id="dec-x")
    srv._proc.kill()
    srv._proc.wait(timeout=TIMEOUT)
    for thread in srv._threads:
        thread.join(timeout=TIMEOUT)
    srv.state = "ready"
    assert js(base, "POST", "/v1/systemone", {"q": 1})[0] == 502
    request, error = events(base, "request", "error")
    assert (request["kind"], error["kind"]) == ("request", "error")
    assert request["detail"]["id"] == error["detail"]["id"]
    assert error["detail"]["message"]


def test_queue_counts_a_slow_relayed_call(ready):
    _, base = ready()
    result: list[int] = []
    worker = threading.Thread(
        target=lambda: result.append(send(base, "POST", "/v1/systemone", b'{"slow": 1.0}')[0])
    )
    worker.start()
    try:
        wait_until(lambda: js(base, "GET", "/admin/state")[1]["queue"] == 1, "queue at 1")
    finally:
        worker.join(TIMEOUT)
    assert result == [200]
    assert js(base, "GET", "/admin/state")[1]["queue"] == 0


def test_two_simultaneous_calls_both_succeed(ready):
    _, base = ready()
    results: dict[int, tuple[int, dict]] = {}

    def call_one(index: int) -> None:
        status, _, raw = send(base, "POST", "/v1/systemone", json.dumps({"q": index}).encode())
        results[index] = (status, json.loads(raw))

    workers = [threading.Thread(target=call_one, args=(i,)) for i in (1, 2)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join(TIMEOUT)
    assert results[1] == (200, {"echo": {"q": 1}, "model": "dec-x"})
    assert results[2] == (200, {"echo": {"q": 2}, "model": "dec-x"})


def test_models_lists_the_decision_model_with_its_kind(ready):
    _, base = ready()
    assert js(base, "GET", "/v1/models")[1]["data"] == [
        {
            "id": "dec-x",
            "object": "model",
            "owned_by": "odyssai-one",
            "kind": "decision",
            "vision": False,
            "audio": False,
        }
    ]
