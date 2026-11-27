"""Chat completions non streame : contrat HTTP sur un vrai Runner (faux runner, mode gen)."""

import json
import sys
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from one.app import Engine
from one.chat import BadRequest, RunnerFailure, build_response, build_runner_request
from one.config import Config
from one.server import make_server
from one.supervisor import Runner

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"
MODEL_ID = "fake-model"
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]


def directive(**fields) -> str:
    """session_id porteur de consignes pour le faux runner (voir sa docstring)."""
    return "test:" + json.dumps(fields)


@pytest.fixture
def runner():
    """Un vrai Runner lance sur le faux runner en mode gen, pret a generer."""
    made = Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1"})
    made.start(timeout_s=10)
    yield made
    made.stop(grace_s=2)


@pytest.fixture
def serve():
    """Lance un serveur sur un Engine et rend son URL de base. Arret propre a la fin du test."""
    started = []

    def start(engine: Engine) -> str:
        server = make_server(engine, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        started.append((server, thread))
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server, thread in started:
        server.shutdown()
        server.server_close()
        thread.join(timeout=TIMEOUT)


@pytest.fixture
def base(runner, serve):
    """URL d'un serveur dont le modele charge est le faux runner."""
    return serve(Engine(Config(), runner=runner, model_id=MODEL_ID))


def post(base: str, payload=None, raw: bytes | None = None):
    """POST /v1/chat/completions en HTTP reel. Rend (statut, corps JSON)."""
    data = raw if raw is not None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=data,
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        resp = urllib.request.urlopen(req, timeout=TIMEOUT)
    except urllib.error.HTTPError as err:
        resp = err
    with resp:
        return resp.getcode(), json.loads(resp.read().decode("utf-8"))


def last_done(runner) -> dict:
    """Dernier evenement `done` recu du runner : son champ `echo` montre ce qui a ete transmis."""
    return next(e for e in reversed(runner.events) if e.get("event") == "done")


def body(**extra) -> dict:
    return {"model": "nom-quelconque", "messages": MESSAGES, **extra}


# --- HTTP : reponses ---------------------------------------------------------------------


def test_text_response_shape(base):
    status, payload = post(base, body(session_id=directive(n_tokens=3, token_text="ab")))
    assert status == 200
    assert payload["object"] == "chat.completion"
    assert payload["id"].startswith("chatcmpl-")
    assert payload["model"] == MODEL_ID
    assert isinstance(payload["created"], int)
    assert payload["choices"][0]["message"] == {"role": "assistant", "content": "ababab"}
    assert payload["choices"][0]["finish_reason"] == "stop"


def test_usage_counts(base):
    status, payload = post(base, body(session_id=directive(n_tokens=4, prompt_tokens=11)))
    assert status == 200
    assert payload["usage"] == {"prompt_tokens": 11, "completion_tokens": 4, "total_tokens": 15}


def test_tool_call_response(base):
    calls = [{"id": "call_1", "type": "function", "function": {"name": "meteo", "arguments": "{}"}}]
    status, payload = post(base, body(session_id=directive(n_tokens=0, echo_tool_calls=calls)))
    assert status == 200
    choice = payload["choices"][0]
    assert choice["message"]["tool_calls"] == calls
    assert choice["message"]["content"] is None
    assert choice["finish_reason"] == "tool_calls"


def test_runner_error_is_500_with_runner_message(base):
    status, payload = post(base, body(session_id=directive(fail=True)))
    assert status == 500
    assert payload == {"error": {"type": "runner_error", "message": "boom"}}


# --- HTTP : transmission au runner (lue dans l'echo du done) -----------------------------


def test_accepted_fields_reach_runner(base, runner):
    tools = [{"type": "function", "function": {"name": "meteo"}}]
    sid = directive(echo_request=True)
    status, _ = post(
        base,
        body(
            tools=tools,
            tool_choice="auto",
            temperature=0.4,
            top_p=0.8,
            stop=["FIN"],
            session_id=sid,
            max_completion_tokens=9,
        ),
    )
    assert status == 200
    echo = last_done(runner)["echo"]
    assert echo["tools"] == tools
    assert echo["tool_choice"] == "auto"
    assert echo["temperature"] == 0.4
    assert echo["top_p"] == 0.8
    assert echo["stop"] == ["FIN"]
    assert echo["session_id"] == sid
    assert echo["messages"] == MESSAGES
    assert echo["max_tokens"] == 9
    assert "max_completion_tokens" not in echo


def test_unknown_keys_and_model_do_not_reach_runner(base, runner):
    status, payload = post(base, body(foo=1, stream=False, session_id=directive(echo_request=True)))
    assert status == 200
    echo = last_done(runner)["echo"]
    assert "foo" not in echo
    assert "model" not in echo
    assert "stream" not in echo
    assert payload["model"] == MODEL_ID


# --- HTTP : erreurs --------------------------------------------------------------------


def test_no_runner_is_503(serve):
    base = serve(Engine(Config()))
    status, payload = post(base, body())
    assert status == 503
    assert payload["error"]["type"] == "no_model_loaded"


@pytest.mark.parametrize(
    "payload",
    [
        {"model": "x"},
        {"model": "x", "messages": []},
        {"model": "x", "messages": "salut"},
        {"model": "x", "messages": MESSAGES, "stream": True},
    ],
    ids=["sans-messages", "messages-vide", "messages-pas-liste", "stream-vrai"],
)
def test_invalid_body_is_400(base, payload):
    status, result = post(base, payload)
    assert status == 400
    assert result["error"]["type"] == "invalid_request_error"


def test_empty_body_is_400(base):
    status, result = post(base, raw=b"")
    assert status == 400
    assert result["error"]["type"] == "invalid_request_error"


# --- Fonctions pures, sans serveur -------------------------------------------------------


def test_build_request_id_and_messages():
    req = build_runner_request(body())
    assert req["id"].startswith("chatcmpl-")
    assert len(req["id"]) == len("chatcmpl-") + 32
    assert req["messages"] == MESSAGES
    assert "model" not in req


def test_build_request_passes_only_present_non_none_keys():
    req = build_runner_request(body(temperature=0, top_p=None, foo=1))
    assert req["temperature"] == 0
    assert "top_p" not in req
    assert "foo" not in req
    assert "tools" not in req
    assert "max_tokens" not in req


def test_build_request_max_tokens_precedence():
    assert build_runner_request(body(max_tokens=5, max_completion_tokens=9))["max_tokens"] == 5
    assert build_runner_request(body(max_completion_tokens=9))["max_tokens"] == 9
    assert build_runner_request(body(max_tokens=None, max_completion_tokens=9))["max_tokens"] == 9


@pytest.mark.parametrize(
    "bad",
    [{}, {"messages": "x"}, {"messages": []}, {"messages": MESSAGES, "stream": True}],
    ids=["vide", "pas-liste", "liste-vide", "stream"],
)
def test_build_request_rejects_bad_body(bad):
    with pytest.raises(BadRequest):
        build_runner_request(bad)


def test_build_response_keeps_content_and_tool_calls_together():
    calls = [{"type": "function", "function": {"name": "f", "arguments": "{}"}}]
    events = [
        {"event": "token", "id": "r", "text": "je "},
        {"event": "token", "id": "r", "text": "regarde"},
        {"event": "done", "id": "r", "finish_reason": "stop", "ntoks": 2, "tool_calls": calls},
    ]
    out = build_response("chatcmpl-r", "m", events, 123)
    message = out["choices"][0]["message"]
    assert message == {"role": "assistant", "content": "je regarde", "tool_calls": calls}
    assert out["choices"][0]["finish_reason"] == "tool_calls"


def test_build_response_without_terminal_raises():
    events = [{"event": "token", "id": "r", "text": "a"}]
    with pytest.raises(RunnerFailure, match="pas rendu de fin"):
        build_response("chatcmpl-r", "m", iter(events), 1)


def test_build_response_error_terminal_raises():
    events = [{"event": "error", "id": "r", "error": "boom"}]
    with pytest.raises(RunnerFailure, match="boom"):
        build_response("chatcmpl-r", "m", events, 1)


def test_build_response_default_usage_and_finish_reason():
    events = [{"event": "done", "id": "r"}]
    out = build_response("chatcmpl-r", "m", events, 7)
    assert out["usage"] == {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": ""}
    assert out["created"] == 7
    assert out["object"] == "chat.completion"
