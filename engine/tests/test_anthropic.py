"""Anthropic Messages (`POST /v1/messages`): conversion, response, stream, HTTP contract on the fake runner.

Pure functions first (no server), then HTTP. The Anthropic body has no `session_id`: the fake runner's
directives are therefore injected into the `gen` command by `Directed`, a wrapper around the real Runner.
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
THINK_MODEL = "qwen3-test"  # not in table: the model writes <think> itself
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "hello"}]


class Directed:
    """Real runner where each `gen` command receives `directives` (fake runner fields) before sending."""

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
    """POST /v1/messages over real HTTP, body read until close. Returns (status, type, body)."""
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
    """Decoded `event:` + `data:` frames, in order. Checks that `data.type` equals the event name."""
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


CALL = {"id": "tu_1", "type": "function", "function": {"name": "weather", "arguments": '{"city": "Lyon"}'}}


# --- request conversion (no server) ---------------------------------------------------------


def test_system_string_becomes_first_message():
    out = anthropic.to_chat_body(body(system="Be brief.", messages=MESSAGES))
    assert out["messages"] == [{"role": "system", "content": "Be brief."}, MESSAGES[0]]


def test_system_blocks_are_joined():
    system = [{"type": "text", "text": "One."}, {"type": "text", "text": "Two."}]
    out = anthropic.to_chat_body(body(system=system))
    assert out["messages"][0] == {"role": "system", "content": "One.\n\nTwo."}


def test_assistant_text_and_tool_use_become_tool_calls():
    content = [
        {"type": "text", "text": "I'm looking."},
        {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Lyon", "unit": "C"}},
    ]
    out = anthropic.to_chat_body(body(messages=[{"role": "assistant", "content": content}]))
    message = out["messages"][0]
    assert message["content"] == "I'm looking."
    assert message["tool_calls"] == [
        {
            "id": "tu_1",
            "type": "function",
            "function": {"name": "weather", "arguments": json.dumps({"city": "Lyon", "unit": "C"})},
        }
    ]
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"city": "Lyon", "unit": "C"}


def test_assistant_tool_use_only_has_null_content():
    content = [{"type": "tool_use", "id": "tu_1", "name": "weather", "input": {}}]
    out = anthropic.to_chat_body(body(messages=[{"role": "assistant", "content": content}]))
    assert out["messages"][0]["content"] is None
    assert len(out["messages"][0]["tool_calls"]) == 1


def test_user_tool_results_come_first_in_block_order_then_text():
    content = [
        {"type": "text", "text": "Thanks"},
        {"type": "tool_result", "tool_use_id": "tu_1", "content": "12 degrees"},
        {
            "type": "tool_result",
            "tool_use_id": "tu_2",
            "content": [{"type": "text", "text": "rain"}, {"type": "text", "text": "light"}],
        },
    ]
    out = anthropic.to_chat_body(body(messages=[{"role": "user", "content": content}]))
    assert out["messages"] == [
        {"role": "tool", "tool_call_id": "tu_1", "content": "12 degrees"},
        {"role": "tool", "tool_call_id": "tu_2", "content": "rain\n\nlight"},
        {"role": "user", "content": "Thanks"},
    ]


def test_tools_and_every_tool_choice_form():
    tools = [{"name": "weather", "description": "Weather", "input_schema": {"type": "object"}}]
    out = anthropic.to_chat_body(body(tools=tools, tool_choice={"type": "auto"}))
    assert out["tools"] == [
        {
            "type": "function",
            "function": {"name": "weather", "description": "Weather", "parameters": {"type": "object"}},
        }
    ]
    assert out["tool_choice"] == "auto"
    assert anthropic.to_chat_body(body(tool_choice={"type": "any"}))["tool_choice"] == "required"
    assert anthropic.to_chat_body(body(tool_choice={"type": "none"}))["tool_choice"] == "none"
    forced = anthropic.to_chat_body(body(tool_choice={"type": "tool", "name": "weather"}))
    assert forced["tool_choice"] == {"type": "function", "function": {"name": "weather"}}


def test_stop_sequences_become_stop_and_metadata_is_not_session():
    out = anthropic.to_chat_body(
        body(stop_sequences=["END"], metadata={"user_id": "u-1"}, temperature=0.3, top_p=0.9, stream=True)
    )
    assert out["stop"] == ["END"]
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
        {"type": "text", "text": "answer"},
    ]
    out = anthropic.to_chat_body(body(messages=[{"role": "assistant", "content": content}]))
    assert out["messages"] == [{"role": "assistant", "content": "answer"}]


@pytest.mark.parametrize(
    "extra, match",
    [
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}, "image"),
        ({"messages": [{"role": "user", "content": [{"type": "document"}]}]}, "document"),
        ({"system": 42}, "system"),
        ({"system": [{"type": "image"}]}, "system"),
        ({"messages": []}, "messages"),
        ({"messages": "hello"}, "messages"),
        ({"messages": [{"role": "robot", "content": "x"}]}, "role"),
        ({"max_tokens": 0}, "max_tokens"),
        ({"max_tokens": "10"}, "max_tokens"),
        ({"stop_sequences": "END"}, "stop_sequences"),
    ],
    ids=[
        "image",
        "document",
        "system-entire",
        "system-bloc-image",
        "messages-empty",
        "messages-text",
        "role-inconnu",
        "max-tokens-zero",
        "max-tokens-text",
        "stop-sequences-text",
    ],
)
def test_invalid_bodies_raise_bad_request(extra, match):
    with pytest.raises(BadRequest, match=match):
        anthropic.to_chat_body(body(**extra))


def test_missing_max_tokens_raises_bad_request():
    bad = {"messages": MESSAGES}
    with pytest.raises(BadRequest, match="max_tokens"):
        anthropic.to_chat_body(bad)


# --- non-streaming response (without server) -------------------------------------------------


def test_build_message_text_only():
    events = [tok("hel"), tok("lo"), done(ntoks=2, prompt_tokens=7)]
    out = anthropic.build_message("msg_x", "fake-model", events, reasoning.Splitter("fake-model"))
    assert out == {
        "id": "msg_x",
        "type": "message",
        "role": "assistant",
        "model": "fake-model",
        "content": [{"type": "text", "text": "hello"}],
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
    assert out["content"] == [
        {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Lyon"}}
    ]
    assert out["stop_reason"] == "tool_use"


def test_build_message_invalid_arguments_give_empty_input():
    for arguments in ("{not json", "[1, 2]", ""):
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
    with pytest.raises(RunnerFailure, match="did not return an end"):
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


# --- stream: event order and indices (without server) ------------------------------------------


def stream_of(events, model="m", splitter_model=None):
    splitter = reasoning.Splitter(splitter_model or model)
    return list(anthropic.stream_events("msg_x", model, events, splitter))


def names(pairs) -> list[str]:
    return [name for name, _ in pairs]


def assert_one_block_at_a_time(pairs) -> None:
    """Each content_block_start is followed by its content_block_stop before the next one."""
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
    pairs = stream_of([tok("hel"), tok("lo"), done(ntoks=2)])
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
    second = {"id": "tu_2", "type": "function", "function": {"name": "time", "arguments": "{}"}}
    pairs = stream_of([tok("I'm checking"), done(tool_calls=[CALL, second])])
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
    assert first_start["content_block"] == {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {}}
    assert pairs[5][1]["delta"] == {"type": "input_json_delta", "partial_json": CALL["function"]["arguments"]}
    assert pairs[7][1]["index"] == 2
    assert pairs[7][1]["content_block"]["name"] == "time"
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
    pairs = stream_of([tok("hello"), {"event": "error", "id": "r", "error": "boom"}, tok("never")])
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
    assert pairs[-1][1]["error"]["message"] == "the runner did not return an end"


# --- HTTP: non-streaming responses -------------------------------------------------------------


def test_text_response_shape(serve, runner):
    base = serve_with(serve, runner, token_texts=["hel", "lo"])
    status, ctype, raw = send(base, body())
    assert status == 200
    assert ctype.startswith("application/json")
    payload = json.loads(raw)
    assert payload["type"] == "message"
    assert payload["role"] == "assistant"
    assert payload["model"] == MODEL_ID
    assert payload["id"].startswith("msg_")
    assert payload["content"] == [{"type": "text", "text": "hello"}]
    assert payload["stop_reason"] == "end_turn"
    assert payload["usage"] == {"input_tokens": 7, "output_tokens": 2, "cache_read_input_tokens": 0}


def test_conversion_reaches_runner(serve, runner):
    base = serve_with(serve, runner, echo_request=True)
    tools = [{"name": "weather", "description": "Weather", "input_schema": {"type": "object"}}]
    messages = [
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Lyon"}}],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "tu_1", "content": "12 degrees"},
                {"type": "text", "text": "Thanks"},
            ],
        },
    ]
    status, _, _ = send(base, body(system="Be brief.", tools=tools, messages=messages, max_tokens=50))
    assert status == 200
    echo = last_done(runner)["echo"]
    assert echo["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "What's the weather?"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "tu_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": '{"city": "Lyon"}'},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "tu_1", "content": "12 degrees"},
        {"role": "user", "content": "Thanks"},
    ]
    assert echo["tools"] == [
        {
            "type": "function",
            "function": {"name": "weather", "description": "Weather", "parameters": {"type": "object"}},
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
        {"type": "tool_use", "id": "tu_1", "name": "weather", "input": {"city": "Lyon"}}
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


# --- HTTP: streaming --------------------------------------------------------------------------


def test_stream_frames_in_order_without_done_marker(serve, runner):
    base = serve_with(serve, runner, token_texts=["hel", "lo"])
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
    assert frames[2][1]["delta"] == {"type": "text_delta", "text": "hel"}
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
    assert frames[2][1]["delta"] == {"type": "input_json_delta", "partial_json": '{"city": "Lyon"}'}


def test_no_model_is_503_json_even_when_streaming(serve):
    base = serve(Engine(Config()))
    for extra in ({}, {"stream": True}):
        status, ctype, raw = send(base, body(**extra))
        assert status == 503
        assert ctype.startswith("application/json")
        payload = json.loads(raw)
        assert payload["type"] == "error"
        assert payload["error"]["type"] == "overloaded_error"
        assert "no model" in payload["error"]["message"]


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


# --- images: `image` block with a base64 source ------------------------------------------------------


def test_base64_image_block_becomes_a_data_uri_part_in_order_with_text():
    body_in = body(
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What do you see?"},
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
            {"type": "text", "text": "What do you see?"},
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
                    {"type": "image", "source": {"type": "url", "url": "https://example.test/a.png"}}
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
    """Tool call held by the runner: one `ping` per interval, outside any block."""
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
    """A tool call streamed by the runner opens its block on the first delta and is not sent again at the
    end."""
    opening = {
        "index": 0,
        "id": "call_1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"c'},
    }
    rest = {"index": 0, "function": {"arguments": 'ity": "Lyon"}'}}
    whole = {
        "id": "call_1",
        "type": "function",
        "function": {"name": "weather", "arguments": '{"city": "Lyon"}'},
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
    assert starts[1] == {"type": "tool_use", "id": "call_1", "name": "weather", "input": {}}
    partial = [d["delta"]["partial_json"] for n, d in pairs if n == "content_block_delta" and d["index"] == 1]
    assert "".join(partial) == '{"city": "Lyon"}'
    assert names(pairs)[-2:] == ["message_delta", "message_stop"]
    message = anthropic.build_message("msg_x", "m", events, reasoning.Splitter("m"))
    assert [block["type"] for block in message["content"]] == ["text", "tool_use"]


def test_usage_splits_cached_part_of_the_prompt():
    done = {"event": "done", "ntoks": 5, "prompt_tokens": 40, "cached_tokens": 32}
    assert anthropic._usage(done) == {"input_tokens": 8, "output_tokens": 5, "cache_read_input_tokens": 32}
