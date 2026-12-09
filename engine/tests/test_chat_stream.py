"""Chat completions streame (SSE) : contrat HTTP sur un vrai Runner (faux runner, mode gen).

Fixtures `runner`, `serve`, `base` : dans conftest.py.
"""

import http.client
import json
import time
from urllib.parse import urlsplit

import pytest
from one.app import Engine
from one.chat import stream_chunks
from one.config import Config

MODEL_ID = "fake-model"
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]


def directive(**fields) -> str:
    return "test:" + json.dumps(fields)


def body(**extra) -> dict:
    return {"model": "nom-quelconque", "messages": MESSAGES, **extra}


def send(base: str, payload: dict) -> tuple[int, str, str]:
    """POST /v1/chat/completions en HTTP reel, corps lu jusqu'a la fermeture. Rend (statut, type, corps)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read().decode("utf-8")
    finally:
        conn.close()


def frames(raw: str) -> list:
    """Trames SSE decodees, dans l'ordre. `[DONE]` reste la chaine "[DONE]"."""
    out = []
    for block in raw.split("\n\n"):
        if not block:
            continue
        assert block.startswith("data: "), block
        payload = block[len("data: ") :]
        out.append(payload if payload == "[DONE]" else json.loads(payload))
    return out


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} non atteint en {TIMEOUT} s")


def stream(base: str, payload: dict) -> list:
    status, ctype, raw = send(base, payload)
    assert status == 200
    assert ctype.startswith("text/event-stream")
    return frames(raw)


# --- HTTP : flux -------------------------------------------------------------------------


def test_stream_order_and_envelope(base):
    status, ctype, raw = send(base, body(stream=True, session_id=directive(n_tokens=3, token_text="ab")))
    assert status == 200
    assert ctype.startswith("text/event-stream")
    items = frames(raw)
    assert items[-1] == "[DONE]"
    chunks = items[:-1]
    assert len(chunks) == 5  # role, 3 tokens, fragment final

    ids = {c["id"] for c in chunks}
    assert len(ids) == 1
    assert next(iter(ids)).startswith("chatcmpl-")
    assert all(c["object"] == "chat.completion.chunk" for c in chunks)
    assert all(c["model"] == MODEL_ID for c in chunks)

    assert chunks[0]["choices"] == [
        {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
    ]
    for token in chunks[1:4]:
        assert token["choices"] == [{"index": 0, "delta": {"content": "ab"}, "finish_reason": None}]
    assert chunks[4]["choices"] == [{"index": 0, "delta": {}, "finish_reason": "stop"}]


def test_tool_call_fragment_before_final(base):
    calls = [{"id": "call_1", "type": "function", "function": {"name": "meteo", "arguments": "{}"}}]
    items = stream(base, body(stream=True, session_id=directive(n_tokens=0, echo_tool_calls=calls)))
    chunks = items[:-1]
    assert items[-1] == "[DONE]"
    tool_fragment = chunks[-2]["choices"][0]
    assert tool_fragment["finish_reason"] is None
    assert tool_fragment["delta"]["tool_calls"] == [{"index": 0, **calls[0]}]
    final = chunks[-1]["choices"][0]
    assert final == {"index": 0, "delta": {}, "finish_reason": "tool_calls"}


def test_usage_only_when_requested(base):
    sid = directive(n_tokens=4, prompt_tokens=11)
    with_usage = stream(base, body(stream=True, stream_options={"include_usage": True}, session_id=sid))
    assert with_usage[-1] == "[DONE]"
    usage = with_usage[-2]
    assert usage["choices"] == []
    assert usage["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 4,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 0},
    }

    without = stream(base, body(stream=True, session_id=sid))
    assert all("usage" not in c for c in without)


def test_error_mid_stream_then_done(base):
    items = stream(base, body(stream=True, session_id=directive(fail=True)))
    assert items[-1] == "[DONE]"
    assert items[-2] == {"error": {"message": "boom", "type": "runner_error"}}


# --- HTTP : erreurs avant le flux (JSON, pas de SSE) -----------------------------------------


def test_no_model_loaded_is_503_json(serve):
    base = serve(Engine(Config()))
    status, ctype, raw = send(base, body(stream=True))
    assert status == 503
    assert ctype.startswith("application/json")
    assert json.loads(raw)["error"]["type"] == "no_model_loaded"


def test_empty_messages_is_400_json(base):
    status, ctype, raw = send(base, {"model": "x", "messages": [], "stream": True})
    assert status == 400
    assert ctype.startswith("application/json")
    assert json.loads(raw)["error"]["type"] == "invalid_request_error"


# --- HTTP : chemin non streame inchange ----------------------------------------------------


def test_stream_false_or_absent_gives_json_completion(base):
    sid = directive(n_tokens=2, token_text="ok")
    for extra in ({"stream": False}, {}):
        status, ctype, raw = send(base, body(session_id=sid, **extra))
        assert status == 200
        assert ctype.startswith("application/json")
        payload = json.loads(raw)
        assert payload["object"] == "chat.completion"
        assert payload["choices"][0]["message"]["content"] == "okok"


# --- HTTP : client parti pendant le flux ---------------------------------------------------


def test_client_disconnect_cancels_and_runner_recovers(base, runner):
    payload = body(stream=True, session_id=directive(n_tokens=200, delay=0.02))
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    first = frames(resp.fp.readline().decode("utf-8") + "\n")[0]
    rid = first["id"]
    resp.close()
    conn.close()

    def cancel_arrived() -> bool:
        return any(
            e.get("event") == "got" and e.get("cmd") == "cancel" and e.get("id") == rid for e in runner.events
        )

    wait_until(cancel_arrived, "annulation du runner")
    wait_until(lambda: runner.state == "ready", "runner ready apres annulation")

    status, _, raw = send(base, body(session_id=directive(n_tokens=2, token_text="ok")))
    assert status == 200
    assert json.loads(raw)["choices"][0]["message"]["content"] == "okok"


# --- Fonctions pures : stream_chunks, sans serveur -----------------------------------------


def run(events, include_usage=False):
    return list(stream_chunks("chatcmpl-x", "m", events, 42, include_usage))


def tok(text):
    return {"event": "token", "id": "r", "text": text}


def test_chunks_nominal():
    out = run([tok("a"), tok("b"), {"event": "done", "id": "r", "finish_reason": "stop", "ntoks": 2}])
    assert [c["choices"][0]["delta"] for c in out] == [
        {"role": "assistant", "content": ""},
        {"content": "a"},
        {"content": "b"},
        {},
    ]
    assert out[-1]["choices"][0]["finish_reason"] == "stop"
    assert all(c["created"] == 42 and c["id"] == "chatcmpl-x" for c in out)


def test_chunks_tool_calls():
    calls = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    out = run([{"event": "done", "id": "r", "tool_calls": calls, "finish_reason": "stop"}])
    assert out[1]["choices"][0]["delta"] == {"tool_calls": [{"index": 0, **calls[0]}]}
    assert out[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_chunks_usage_totals_and_empty_choices():
    done = {"event": "done", "id": "r", "finish_reason": "stop", "ntoks": 5, "prompt_tokens": 3}
    out = run([done], include_usage=True)
    assert out[-1]["choices"] == []
    assert out[-1]["usage"] == {
        "prompt_tokens": 3,
        "completion_tokens": 5,
        "total_tokens": 8,
        "prompt_tokens_details": {"cached_tokens": 0},
    }


def test_chunks_error_is_last():
    out = run([tok("a"), {"event": "error", "id": "r", "error": "boom"}, tok("jamais")])
    assert out[-1] == {"error": {"message": "boom", "type": "runner_error"}}
    assert all("error" not in c for c in out[:-1])
    assert len(out) == 3  # role, token, erreur


def test_chunks_iterator_without_terminal_is_error():
    out = run([tok("a")])
    assert out[-1] == {"error": {"message": "le runner n'a pas rendu de fin", "type": "runner_error"}}
    assert len(out) == 3


def test_chunks_empty_text_token_is_ignored():
    out = run([tok(""), tok(None), {"event": "done", "id": "r", "finish_reason": "stop"}])
    assert [c["choices"][0]["delta"] for c in out] == [{"role": "assistant", "content": ""}, {}]


# --- Reflexion en streaming : fragments reasoning_content, HTTP sur le faux runner ----------------

THINK_MODEL = "qwen3-test"  # hors table : le modele ecrit lui-meme <think>


@pytest.fixture
def think_base(runner, serve):
    """Serveur dont le modele est `qwen3-test` : les balises <think> sont separees."""
    return serve(Engine(Config(), runner=runner, model_id=THINK_MODEL))


def deltas(items: list) -> list[dict]:
    """Les `delta` des fragments de texte : sans [DONE], sans le role initial ni le fragment final."""
    return [c["choices"][0]["delta"] for c in items[1:-2]]


def test_reasoning_fragments_come_before_content(think_base):
    texts = ["<think>", "rai", "sonnement</", "think>", "391"]
    items = stream(think_base, body(stream=True, session_id=directive(token_texts=texts)))
    assert items[-1] == "[DONE]"
    pieces = deltas(items)
    kinds = [next(iter(delta)) for delta in pieces]
    assert kinds == ["reasoning_content", "reasoning_content", "content"]
    assert [delta["reasoning_content"] for delta in pieces[:-1]] == ["rai", "sonnement"]
    assert pieces[-1] == {"content": "391"}
    final = items[-2]["choices"][0]
    assert final == {"index": 0, "delta": {}, "finish_reason": "stop"}


def test_tag_cut_between_tokens_is_never_visible(think_base):
    texts = ["<thi", "nk>raison", "nement</th", "ink>réponse"]
    items = stream(think_base, body(stream=True, session_id=directive(token_texts=texts)))
    assert items[-1] == "[DONE]"
    pieces = deltas(items)
    for delta in pieces:
        for value in delta.values():
            assert "<" not in value and ">" not in value, value
    reasoning_text = "".join(d.get("reasoning_content", "") for d in pieces)
    content_text = "".join(d.get("content", "") for d in pieces)
    assert (reasoning_text, content_text) == ("raisonnement", "réponse")


def test_plain_stream_has_no_reasoning_fragment(think_base):
    items = stream(think_base, body(stream=True, session_id=directive(token_texts=["bon", "jour"])))
    assert all("reasoning_content" not in d for d in deltas(items))
    assert [d["content"] for d in deltas(items)] == ["bon", "jour"]


def test_tool_call_after_reasoning_only(think_base):
    calls = [{"id": "call_1", "type": "function", "function": {"name": "meteo", "arguments": "{}"}}]
    sid = directive(token_texts=["<think>il faut la meteo</think>"], echo_tool_calls=calls)
    items = stream(think_base, body(stream=True, session_id=sid))
    assert items[-1] == "[DONE]"
    pieces = deltas(items)
    assert pieces == [
        {"reasoning_content": "il faut la meteo"},
        {"tool_calls": [{"index": 0, **calls[0]}]},
    ]
    assert items[-2]["choices"][0]["finish_reason"] == "tool_calls"


def progress(ntoks):
    return {"event": "progress", "id": "r", "phase": "decode", "ntoks": ntoks, "prompt_tokens": 9}


def ticking(*times):
    """Horloge qui rend `times` dans l'ordre, puis reste sur le dernier."""
    left = list(times)
    return lambda: left.pop(0) if len(left) > 1 else left[0]


def test_chunks_progress_keeps_the_stream_alive():
    """Appel d'outil retenu par le runner : une reflexion vide par intervalle, pas un delta `{}`."""
    calls = [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}]
    events = [progress(1), progress(2), progress(3), {"event": "done", "id": "r", "tool_calls": calls}]
    # depart 0 ; progress a 1 s (trop tot), 2 s (fragment), 3 s (trop tot apres le fragment de 2 s)
    out = list(stream_chunks("chatcmpl-x", "m", events, 42, False, None, ticking(0, 1, 2, 2, 3)))
    assert [c["choices"][0]["delta"] for c in out] == [
        {"role": "assistant", "content": ""},
        {"reasoning_content": ""},
        {"tool_calls": [{"index": 0, **calls[0]}]},
        {},
    ]
    assert [c["choices"][0]["finish_reason"] for c in out] == [None, None, None, "tool_calls"]


def test_chunks_progress_is_silent_right_after_text():
    out = list(
        stream_chunks(
            "chatcmpl-x",
            "m",
            [tok("a"), progress(2), {"event": "done", "id": "r", "finish_reason": "stop"}],
            42,
            False,
            None,
            ticking(0, 5, 6),
        )
    )
    assert [c["choices"][0]["delta"] for c in out] == [
        {"role": "assistant", "content": ""},
        {"content": "a"},
        {},
    ]


def test_chunks_tool_call_streamed_piece_by_piece():
    """Les `tool_delta` du runner partent tels quels ; l'appel deja diffuse n'est pas renvoye a la fin."""
    opening = {"index": 0, "id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"a'}}
    rest = {"index": 0, "function": {"arguments": '": 1}'}}
    whole = {"id": "call_1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
    late = {"id": "call_2", "type": "function", "function": {"name": "g", "arguments": "{}"}}
    events = [
        {"event": "tool_delta", "id": "r", "ntoks": 3, "call": opening},
        {"event": "tool_delta", "id": "r", "ntoks": 6, "call": rest},
        {"event": "done", "id": "r", "tool_calls": [whole, late], "tool_calls_streamed": 1},
    ]
    out = run(events)
    assert [c["choices"][0]["delta"] for c in out] == [
        {"role": "assistant", "content": ""},
        {"tool_calls": [opening]},
        {"tool_calls": [rest]},
        {"tool_calls": [{"index": 1, **late}]},
        {},
    ]
    assert out[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_usage_carries_cached_tokens():
    done = {
        "event": "done",
        "id": "r",
        "finish_reason": "stop",
        "ntoks": 5,
        "prompt_tokens": 40,
        "cached_tokens": 32,
    }
    out = run([done], include_usage=True)
    assert out[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 32}
    assert out[-1]["usage"]["prompt_tokens"] == 40
