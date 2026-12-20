"""Messages Anthropic (`POST /v1/messages`) : conversion, reponse, flux, et contrat HTTP sur le faux runner.

Fonctions pures d'abord (sans serveur), puis HTTP. Le corps Anthropic n'a pas de `session_id` : les consignes
du faux runner sont donc injectees dans la commande `gen` par `Directed`, un enrobage du vrai Runner.
"""

import http.client
import json
from urllib.parse import urlsplit

import pytest
from one import anthropic, chat, reasoning
from one.anthropic import BadRequest, RunnerFailure
from one.app import Engine
from one.config import Config

MODEL_ID = "fake-model"
THINK_MODEL = "qwen3-test"  # hors table : le modele ecrit lui-meme <think>
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]


class Directed:
    """Runner reel dont chaque commande `gen` recoit `directives` (champs du faux runner) avant envoi."""

    def __init__(self, inner, **directives):
        self._inner = inner
        self._directives = directives

    def generate(self, request):
        return self._inner.generate({**request, **self._directives})

    def __getattr__(self, name):
        return getattr(self._inner, name)


def serve_with(serve, runner, model_id: str = MODEL_ID, **directives) -> str:
    return serve(Engine(Config(), runner=Directed(runner, **directives), model_id=model_id))


def send(base: str, payload=None, raw: bytes | None = None) -> tuple[int, str, str]:
    """POST /v1/messages en HTTP reel, corps lu jusqu'a la fermeture. Rend (statut, type, corps)."""
    data = raw if raw is not None else json.dumps(payload).encode("utf-8")
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        conn.request("POST", "/v1/messages", body=data, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read().decode("utf-8")
    finally:
        conn.close()


def sse_frames(raw: str) -> list[tuple[str, dict]]:
    """Trames `event:` + `data:` decodees, dans l'ordre. Verifie que `data.type` egale le nom d'evenement."""
    out = []
    for block in raw.split("\n\n"):
        if not block:
            continue
        lines = block.split("\n")
        assert len(lines) == 2, block
        assert lines[0].startswith("event: "), block
        assert lines[1].startswith("data: "), block
        name = lines[0][len("event: ") :]
        data = json.loads(lines[1][len("data: ") :])
        assert data["type"] == name, block
        out.append((name, data))
    return out


def body(**extra) -> dict:
    return {"model": "nom-quelconque", "max_tokens": 64, "messages": MESSAGES, **extra}


def last_done(runner) -> dict:
    return next(e for e in reversed(runner.events) if e.get("event") == "done")


def tok(text: str) -> dict:
    return {"event": "token", "id": "r", "text": text}


def done(**fields) -> dict:
    return {"event": "done", "id": "r", "finish_reason": "stop", **fields}


CALL = {"id": "tu_1", "type": "function", "function": {"name": "meteo", "arguments": '{"ville": "Lyon"}'}}


# --- conversion de la requete (sans serveur) -------------------------------------------------


def test_system_string_becomes_first_message():
    out = anthropic.to_chat_body(body(system="Sois bref.", messages=MESSAGES))
    assert out["messages"] == [{"role": "system", "content": "Sois bref."}, MESSAGES[0]]


def test_system_blocks_are_joined():
    system = [{"type": "text", "text": "Un."}, {"type": "text", "text": "Deux."}]
    out = anthropic.to_chat_body(body(system=system))
    assert out["messages"][0] == {"role": "system", "content": "Un.\n\nDeux."}


def test_assistant_text_and_tool_use_become_tool_calls():
    content = [
        {"type": "text", "text": "Je regarde."},
        {"type": "tool_use", "id": "tu_1", "name": "meteo", "input": {"ville": "Lyon", "unite": "C"}},
    ]
    out = anthropic.to_chat_body(body(messages=[{"role": "assistant", "content": content}]))
    message = out["messages"][0]
    assert message["content"] == "Je regarde."
    assert message["tool_calls"] == [
        {
            "id": "tu_1",
            "type": "function",
            "function": {"name": "meteo", "arguments": json.dumps({"ville": "Lyon", "unite": "C"})},
        }
    ]
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"ville": "Lyon", "unite": "C"}


def test_assistant_tool_use_only_has_null_content():
    content = [{"type": "tool_use", "id": "tu_1", "name": "meteo", "input": {}}]
    out = anthropic.to_chat_body(body(messages=[{"role": "assistant", "content": content}]))
    assert out["messages"][0]["content"] is None
    assert len(out["messages"][0]["tool_calls"]) == 1


def test_user_tool_results_come_first_in_block_order_then_text():
    content = [
        {"type": "text", "text": "Merci"},
        {"type": "tool_result", "tool_use_id": "tu_1", "content": "12 degres"},
        {
            "type": "tool_result",
            "tool_use_id": "tu_2",
            "content": [{"type": "text", "text": "pluie"}, {"type": "text", "text": "faible"}],
        },
    ]
    out = anthropic.to_chat_body(body(messages=[{"role": "user", "content": content}]))
    assert out["messages"] == [
        {"role": "tool", "tool_call_id": "tu_1", "content": "12 degres"},
        {"role": "tool", "tool_call_id": "tu_2", "content": "pluie\n\nfaible"},
        {"role": "user", "content": "Merci"},
    ]


def test_tools_and_every_tool_choice_form():
    tools = [{"name": "meteo", "description": "Temps", "input_schema": {"type": "object"}}]
    out = anthropic.to_chat_body(body(tools=tools, tool_choice={"type": "auto"}))
    assert out["tools"] == [
        {
            "type": "function",
            "function": {"name": "meteo", "description": "Temps", "parameters": {"type": "object"}},
        }
    ]
    assert out["tool_choice"] == "auto"
    assert anthropic.to_chat_body(body(tool_choice={"type": "any"}))["tool_choice"] == "required"
    assert anthropic.to_chat_body(body(tool_choice={"type": "none"}))["tool_choice"] == "none"
    forced = anthropic.to_chat_body(body(tool_choice={"type": "tool", "name": "meteo"}))
    assert forced["tool_choice"] == {"type": "function", "function": {"name": "meteo"}}


def test_stop_sequences_become_stop_and_metadata_is_not_session():
    out = anthropic.to_chat_body(
        body(stop_sequences=["FIN"], metadata={"user_id": "u-1"}, temperature=0.3, top_p=0.9, stream=True)
    )
    assert out["stop"] == ["FIN"]
    assert out["temperature"] == 0.3
    assert out["top_p"] == 0.9
    assert out["stream"] is True
    assert "session_id" not in out
    assert "metadata" not in out
    assert "stop_sequences" not in out


def test_thinking_object_is_passed_through():
    thinking = {"type": "enabled", "budget_tokens": 1000}
    assert anthropic.to_chat_body(body(thinking=thinking))["thinking"] == thinking


def test_thinking_blocks_in_history_are_ignored():
    content = [
        {"type": "thinking", "thinking": "avant", "signature": "s"},
        {"type": "redacted_thinking", "data": "xyz"},
        {"type": "text", "text": "reponse"},
    ]
    out = anthropic.to_chat_body(body(messages=[{"role": "assistant", "content": content}]))
    assert out["messages"] == [{"role": "assistant", "content": "reponse"}]


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}, "image"),
        ({"messages": [{"role": "user", "content": [{"type": "document"}]}]}, "document"),
        ({"system": 42}, "system"),
        ({"system": [{"type": "image"}]}, "system"),
        ({"messages": []}, "messages"),
        ({"messages": "salut"}, "messages"),
        ({"messages": [{"role": "robot", "content": "x"}]}, "role"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": "10"}, "max_tokens"),
        ({"stop_sequences": "FIN"}, "stop_sequences"),
    ],
    ids=[
        "image",
        "document",
        "system-entier",
        "system-bloc-image",
        "messages-vide",
        "messages-texte",
        "role-inconnu",
        "max-tokens-zero",
        "max-tokens-texte",
        "stop-sequences-texte",
    ],
)
def test_invalid_bodies_raise_bad_request(extra, match):
    with pytest.raises(BadRequest, match=match):
        anthropic.to_chat_body(body(**extra))


def test_missing_max_tokens_raises_bad_request():
    bad = {"messages": MESSAGES}
    with pytest.raises(BadRequest, match="max_tokens"):
        anthropic.to_chat_body(bad)


# --- reponse hors streaming (sans serveur) ---------------------------------------------------


def test_build_message_text_only():
    events = [tok("bon"), tok("jour"), done(ntoks=2, prompt_tokens=7)]
    out = anthropic.build_message("msg_x", "fake-model", events, reasoning.Splitter("fake-model"))
    assert out == {
        "id": "msg_x",
        "type": "message",
        "role": "assistant",
        "model": "fake-model",
        "content": [{"type": "text", "text": "bonjour"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 7, "output_tokens": 2, "cache_read_input_tokens": 0},
    }


def test_build_message_reasoning_then_text():
    events = [tok("<think>r</think>"), tok("t"), done(ntoks=2)]
    out = anthropic.build_message("msg_x", THINK_MODEL, events, reasoning.Splitter(THINK_MODEL))
    assert out["content"] == [
        {"type": "thinking", "thinking": "r", "signature": ""},
        {"type": "text", "text": "t"},
    ]


def test_build_message_tool_call_input_is_object():
    events = [done(tool_calls=[CALL])]
    out = anthropic.build_message("msg_x", "m", events, reasoning.Splitter("m"))
    assert out["content"] == [{"type": "tool_use", "id": "tu_1", "name": "meteo", "input": {"ville": "Lyon"}}]
    assert out["stop_reason"] == "tool_use"


def test_build_message_invalid_arguments_give_empty_input():
    for arguments in ("{pas du json", "[1, 2]", ""):
        call = {"id": "tu_1", "type": "function", "function": {"name": "f", "arguments": arguments}}
        out = anthropic.build_message("msg_x", "m", [done(tool_calls=[call])], reasoning.Splitter("m"))
        assert out["content"][0]["input"] == {}, arguments


def test_build_message_length_is_max_tokens():
    out = anthropic.build_message(
        "msg_x", "m", [tok("a"), done(finish_reason="length")], reasoning.Splitter("m")
    )
    assert out["stop_reason"] == "max_tokens"


def test_build_message_error_and_missing_terminal_raise():
    with pytest.raises(RunnerFailure, match="boom"):
        anthropic.build_message(
            "msg_x", "m", [{"event": "error", "id": "r", "error": "boom"}], reasoning.Splitter("m")
        )
    with pytest.raises(RunnerFailure, match="pas rendu de fin"):
        anthropic.build_message("msg_x", "m", [tok("a")], reasoning.Splitter("m"))


def test_sse_frame_format():
    assert anthropic.sse("ping", {"type": "ping", "x": "é"}) == (
        b'event: ping\ndata: {"type":"ping","x":"\xc3\xa9"}\n\n'
    )


def test_error_body_shape():
    assert anthropic.error_body("api_error", "m") == {
        "type": "error",
        "error": {"type": "api_error", "message": "m"},
    }
    assert anthropic.message_id().startswith("msg_")
    assert len(anthropic.message_id()) == len("msg_") + 32


# --- flux : ordre des evenements et indices (sans serveur) ------------------------------------


def stream_of(events, model="m", splitter_model=None):
    splitter = reasoning.Splitter(splitter_model or model)
    return list(anthropic.stream_events("msg_x", model, events, splitter))


def names(pairs) -> list[str]:
    return [name for name, _ in pairs]


def assert_one_block_at_a_time(pairs) -> None:
    """Chaque content_block_start est suivi de son content_block_stop avant le suivant."""
    open_index = None
    for name, data in pairs:
        if name == "content_block_start":
            assert open_index is None, data
            open_index = data["index"]
        elif name == "content_block_delta":
            assert data["index"] == open_index, data
        elif name == "content_block_stop":
            assert data["index"] == open_index, data
            open_index = None
    assert open_index is None


def test_stream_text_only():
    pairs = stream_of([tok("bon"), tok("jour"), done(ntoks=2)])
    assert names(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert pairs[1][1]["content_block"] == {"type": "text", "text": ""}
    assert pairs[1][1]["index"] == 0
    assert pairs[4][1]["index"] == 0
    assert pairs[5][1]["delta"] == {"stop_reason": "end_turn", "stop_sequence": None}
    assert_one_block_at_a_time(pairs)


def test_stream_reasoning_then_text():
    pairs = stream_of([tok("<think>r</think>"), tok("t"), done()], splitter_model=THINK_MODEL)
    assert names(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert pairs[1][1]["content_block"]["type"] == "thinking"
    assert pairs[2][1]["delta"] == {"type": "thinking_delta", "thinking": "r"}
    assert pairs[4][1]["content_block"]["type"] == "text"
    assert pairs[4][1]["index"] == 1
    assert pairs[5][1]["delta"] == {"type": "text_delta", "text": "t"}
    assert_one_block_at_a_time(pairs)


def test_stream_text_then_two_tool_calls():
    second = {"id": "tu_2", "type": "function", "function": {"name": "heure", "arguments": "{}"}}
    pairs = stream_of([tok("je regarde"), done(tool_calls=[CALL, second])])
    assert names(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    first_start = pairs[4][1]
    assert first_start["index"] == 1
    assert first_start["content_block"] == {"type": "tool_use", "id": "tu_1", "name": "meteo", "input": {}}
    assert pairs[5][1]["delta"] == {"type": "input_json_delta", "partial_json": CALL["function"]["arguments"]}
    assert pairs[7][1]["index"] == 2
    assert pairs[7][1]["content_block"]["name"] == "heure"
    assert pairs[10][1]["delta"]["stop_reason"] == "tool_use"
    assert_one_block_at_a_time(pairs)


def test_stream_tool_call_only():
    pairs = stream_of([done(tool_calls=[CALL])])
    assert names(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert pairs[1][1]["index"] == 0
    assert_one_block_at_a_time(pairs)


def test_stream_error_closes_open_block_and_stops():
    pairs = stream_of([tok("bon"), {"event": "error", "id": "r", "error": "boom"}, tok("jamais")])
    assert names(pairs) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "error",
    ]
    assert pairs[-1][1] == {"type": "error", "error": {"type": "api_error", "message": "boom"}}
    assert_one_block_at_a_time(pairs)


def test_stream_without_terminal_is_error():
    pairs = stream_of([tok("a")])
    assert names(pairs)[-1] == "error"
    assert pairs[-1][1]["error"]["message"] == "le runner n'a pas rendu de fin"


# --- HTTP : reponses hors streaming -----------------------------------------------------------


def test_text_response_shape(serve, runner):
    base = serve_with(serve, runner, token_texts=["bon", "jour"])
    status, ctype, raw = send(base, body())
    assert status == 200
    assert ctype.startswith("application/json")
    payload = json.loads(raw)
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["model"] == MODEL_ID
    assert payload["id"].startswith("msg_")
    assert payload["content"] == [{"type": "text", "text": "bonjour"}]
    assert payload["stop_reason"] == "end_turn"
    assert payload["usage"] == {"input_tokens": 7, "output_tokens": 2, "cache_read_input_tokens": 0}


def test_conversion_reaches_runner(serve, runner):
    base = serve_with(serve, runner, echo_request=True)
    tools = [{"name": "meteo", "description": "Temps", "input_schema": {"type": "object"}}]
    messages = [
        {"role": "user", "content": "Quel temps ?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "meteo", "input": {"ville": "Lyon"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "12 degres"},
                {"type": "text", "text": "Merci"},
            ],
        },
    ]
    status, _, _ = send(base, body(system="Sois bref.", tools=tools, messages=messages, max_tokens=50))
    assert status == 200
    echo = last_done(runner)["echo"]
    assert echo["messages"] == [
        {"role": "system", "content": "Sois bref."},
        {"role": "user", "content": "Quel temps ?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tu_1",
                    "type": "function",
                    "function": {"name": "meteo", "arguments": '{"ville": "Lyon"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tu_1", "content": "12 degres"},
        {"role": "user", "content": "Merci"},
    ]
    assert echo["tools"] == [
        {
            "type": "function",
            "function": {"name": "meteo", "description": "Temps", "parameters": {"type": "object"}},
        }
    ]
    assert echo["max_tokens"] == 50


def test_tool_use_response(serve, runner):
    base = serve_with(serve, runner, token_texts=[], echo_tool_calls=[CALL])
    status, _, raw = send(base, body())
    assert status == 200
    payload = json.loads(raw)
    assert payload["stop_reason"] == "tool_use"
    assert payload["content"] == [
        {"type": "tool_use", "id": "tu_1", "name": "meteo", "input": {"ville": "Lyon"}}
    ]


def test_runner_error_is_500_api_error(serve, runner):
    base = serve_with(serve, runner, fail=True)
    status, _, raw = send(base, body())
    assert status == 500
    assert json.loads(raw) == {"type": "error", "error": {"type": "api_error", "message": "boom"}}


def test_engine_refusal_is_400_invalid_request_error(serve, runner):
    base = serve_with(
        serve,
        runner,
        fail={
            "status": 400,
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
            "error": "prompt exceeds the context window",
        },
    )
    status, _, raw = send(base, body())
    assert status == 400
    assert json.loads(raw) == {
        "type": "error",
        "error": {"type": "invalid_request_error", "message": "prompt exceeds the context window"},
    }


# --- HTTP : flux ------------------------------------------------------------------------------


def test_stream_frames_in_order_without_done_marker(serve, runner):
    base = serve_with(serve, runner, token_texts=["bon", "jour"])
    status, ctype, raw = send(base, body(stream=True))
    assert status == 200
    assert ctype.startswith("text/event-stream")
    assert "[DONE]" not in raw
    frames = sse_frames(raw)
    assert names(frames) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert frames[0][1]["message"]["id"].startswith("msg_")
    assert frames[0][1]["message"]["model"] == MODEL_ID
    assert frames[2][1]["delta"] == {"type": "text_delta", "text": "bon"}
    assert frames[5][1]["usage"] == {"input_tokens": 7, "output_tokens": 2, "cache_read_input_tokens": 0}


def test_stream_tool_use_frames(serve, runner):
    base = serve_with(serve, runner, token_texts=[], echo_tool_calls=[CALL])
    _, _, raw = send(base, body(stream=True))
    frames = sse_frames(raw)
    assert names(frames) == [
        "message_start",
        "content_block_start",
        "content_block_delta",
        "content_block_stop",
        "message_delta",
        "message_stop",
    ]
    assert frames[2][1]["delta"] == {"type": "input_json_delta", "partial_json": '{"ville": "Lyon"}'}


def test_no_model_is_503_json_even_when_streaming(serve):
    base = serve(Engine(Config()))
    for extra in ({}, {"stream": True}):
        status, ctype, raw = send(base, body(**extra))
        assert status == 503
        assert ctype.startswith("application/json")
        payload = json.loads(raw)
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "overloaded_error"
        assert "aucun modele" in payload["error"]["message"]


def test_missing_max_tokens_is_400(base):
    status, ctype, raw = send(base, {"model": "x", "messages": MESSAGES})
    assert status == 400
    assert json.loads(raw)["error"]["type"] == "invalid_request_error"


def test_empty_body_is_400(base):
    status, _, raw = send(base, raw=b"")
    assert status == 400
    assert json.loads(raw)["error"]["type"] == "invalid_request_error"


def test_stream_runner_error_sends_error_event_then_ends(serve, runner):
    base = serve_with(serve, runner, fail=True)
    status, ctype, raw = send(base, body(stream=True))
    assert status == 200
    assert ctype.startswith("text/event-stream")
    frames = sse_frames(raw)
    assert names(frames) == ["message_start", "error"]
    assert frames[-1][1] == {"type": "error", "error": {"type": "api_error", "message": "boom"}}


def test_think_model_splits_reasoning_over_http(serve, runner):
    base = serve_with(serve, runner, model_id=THINK_MODEL, token_texts=["<think>r</think>", "t"])
    status, _, raw = send(base, body())
    assert status == 200
    payload = json.loads(raw)
    assert payload["model"] == THINK_MODEL
    assert payload["content"] == [
        {"type": "thinking", "thinking": "r", "signature": ""},
        {"type": "text", "text": "t"},
    ]


def test_whitespace_before_a_tool_call_is_not_a_text_block():
    call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
    events = [{"event": "token", "text": "\n\n"}, {"event": "done", "tool_calls": [call]}]
    message = anthropic.build_message("msg_1", "m", events, reasoning.Splitter("plain-model"))
    assert [block["type"] for block in message["content"]] == ["tool_use"]
    response = chat.build_response("chatcmpl-1", "m", events, 0)
    assert response["choices"][0]["message"]["content"] is None


# --- images : bloc `image` en source base64 ---------------------------------------------------------


def test_base64_image_block_becomes_a_data_uri_part_in_order_with_text():
    body_in = body(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Que vois-tu ?"},
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": "AAAA"},
                    },
                ],
            }
        ]
    )
    (message,) = anthropic.to_chat_body(body_in)["messages"]
    assert message == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Que vois-tu ?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        ],
    }


def test_user_message_without_image_keeps_the_joined_string():
    body_in = body(
        messages=[{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]
    )
    assert anthropic.to_chat_body(body_in)["messages"] == [{"role": "user", "content": "a\n\nb"}]


def test_url_image_source_is_refused_with_an_anthropic_400_message():
    body_in = body(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "url", "url": "https://exemple.test/a.png"}}
                ],
            }
        ]
    )
    with pytest.raises(BadRequest, match="base64"):
        anthropic.to_chat_body(body_in)


def test_image_in_an_assistant_message_is_refused():
    body_in = body(
        messages=[
            {
                "role": "assistant",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "A"}}
                ],
            }
        ]
    )
    with pytest.raises(BadRequest):
        anthropic.to_chat_body(body_in)


def test_stream_progress_becomes_ping_and_build_message_ignores_it():
    """Appel d'outil retenu par le runner : un `ping` par intervalle, hors de tout bloc."""
    held = {"event": "progress", "id": "r", "phase": "decode", "ntoks": 1}
    events = [held, held, done(tool_calls=[CALL], ntoks=5)]
    times = [0, 1, 2, 2, 9]
    pairs = list(anthropic.stream_events("msg_x", "m", events, reasoning.Splitter("m"), lambda: times.pop(0)))
    assert names(pairs)[:2] == ["message_start", "ping"]
    assert names(pairs).count("ping") == 1
    assert pairs[1][1] == {"type": "ping"}
    assert_one_block_at_a_time(pairs)
    message = anthropic.build_message("msg_x", "m", events, reasoning.Splitter("m"))
    assert [block["type"] for block in message["content"]] == ["tool_use"]


def test_stream_tool_call_piece_by_piece():
    """Un appel diffuse par le runner ouvre son bloc au premier delta et n'est pas renvoye a la fin."""
    opening = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "meteo", "arguments": '{"v'},
    }
    rest = {"index": 0, "function": {"arguments": 'ille": "Lyon"}'}}
    whole = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "meteo", "arguments": '{"ville": "Lyon"}'},
    }
    events = [
        tok("ok"),
        {"event": "tool_delta", "id": "r", "call": opening},
        {"event": "tool_delta", "id": "r", "call": rest},
        done(tool_calls=[whole], tool_calls_streamed=1),
    ]
    pairs = stream_of(events)
    assert_one_block_at_a_time(pairs)
    starts = [data["content_block"] for name, data in pairs if name == "content_block_start"]
    assert [block["type"] for block in starts] == ["text", "tool_use"]
    assert starts[1] == {"type": "tool_use", "id": "call_1", "name": "meteo", "input": {}}
    partial = [d["delta"]["partial_json"] for n, d in pairs if n == "content_block_delta" and d["index"] == 1]
    assert "".join(partial) == '{"ville": "Lyon"}'
    assert names(pairs)[-2:] == ["message_delta", "message_stop"]
    message = anthropic.build_message("msg_x", "m", events, reasoning.Splitter("m"))
    assert [block["type"] for block in message["content"]] == ["text", "tool_use"]


def test_usage_splits_cached_part_of_the_prompt():
    done = {"event": "done", "ntoks": 5, "prompt_tokens": 40, "cached_tokens": 32}
    assert anthropic._usage(done) == {"input_tokens": 8, "output_tokens": 5, "cache_read_input_tokens": 32}
