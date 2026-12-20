"""Chat completions non streame : contrat HTTP sur un vrai Runner (faux runner, mode gen).

Fixtures `runner`, `serve`, `base` : dans conftest.py.
"""

import json
import urllib.error
import urllib.request

import pytest
from one import chat, reasoning
from one.app import Engine
from one.chat import (
    BadRequest,
    RunnerFailure,
    build_response,
    build_runner_request,
    stream_chunks,
    thinking_params,
)
from one.config import Config

MODEL_ID = "fake-model"
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]


def directive(**fields) -> str:
    """session_id porteur de consignes pour le faux runner (voir sa docstring)."""
    return "test:" + json.dumps(fields)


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
    assert payload["usage"] == {
        "prompt_tokens": 11,
        "completion_tokens": 4,
        "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 0},
    }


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


ENGINE_REFUSAL = {
    "status": 400,
    "type": "invalid_request_error",
    "code": "context_length_exceeded",
    "error": "prompt exceeds the context window",
}


def test_engine_refusal_is_400_with_its_type_and_code(base):
    status, payload = post(base, body(session_id=directive(fail=ENGINE_REFUSAL)))
    assert status == 400
    assert payload == {
        "error": {
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
            "message": "prompt exceeds the context window",
        }
    }


def test_engine_refusal_in_a_stream_keeps_its_type_and_code():
    chunks = list(stream_chunks("r", "m", [{"event": "error", "id": "r", **ENGINE_REFUSAL}], 0, False, None))
    assert chunks[-1] == {
        "error": {
            "type": "invalid_request_error",
            "code": "context_length_exceeded",
            "message": "prompt exceeds the context window",
        }
    }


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
            top_k=64,
            min_p=0.05,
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
    assert echo["top_k"] == 64
    assert echo["min_p"] == 0.05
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
    ],
    ids=["sans-messages", "messages-vide", "messages-pas-liste"],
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
    [{}, {"messages": "x"}, {"messages": []}],
    ids=["vide", "pas-liste", "liste-vide"],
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
    assert out["usage"] == {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "total_tokens": 0,
        "prompt_tokens_details": {"cached_tokens": 0},
    }
    assert out["choices"][0]["finish_reason"] == "stop"
    assert out["choices"][0]["message"] == {"role": "assistant", "content": ""}
    assert out["created"] == 7
    assert out["object"] == "chat.completion"


# --- Reflexion : reasoning_content, HTTP sur le faux runner ------------------------------------

THINK_MODEL = "qwen3-test"  # hors table : le modele ecrit lui-meme <think>


@pytest.fixture
def think_base(runner, serve):
    """Serveur dont le modele est `qwen3-test` : les balises <think> sont separees."""
    return serve(Engine(Config(), runner=runner, model_id=THINK_MODEL))


def test_reasoning_is_separated_from_content(think_base):
    texts = ["<think>", "rai", "sonnement</think>", "391"]
    status, payload = post(think_base, body(session_id=directive(token_texts=texts)))
    assert status == 200
    message = payload["choices"][0]["message"]
    assert message == {"role": "assistant", "content": "391", "reasoning_content": "raisonnement"}


def test_reasoning_key_absent_when_there_is_none(think_base):
    status, payload = post(think_base, body(session_id=directive(token_texts=["391"])))
    assert status == 200
    message = payload["choices"][0]["message"]
    assert message == {"role": "assistant", "content": "391"}


def test_tool_call_with_only_reasoning_has_null_content(think_base):
    calls = [{"id": "call_1", "type": "function", "function": {"name": "meteo", "arguments": "{}"}}]
    sid = directive(token_texts=["<think>il faut la meteo</think>"], echo_tool_calls=calls)
    status, payload = post(think_base, body(session_id=sid))
    assert status == 200
    choice = payload["choices"][0]
    assert choice["message"]["content"] is None
    assert choice["message"]["reasoning_content"] == "il faut la meteo"
    assert choice["message"]["tool_calls"] == calls
    assert choice["finish_reason"] == "tool_calls"


def test_thinking_controls_reach_runner(think_base, runner):
    sid = directive(echo_request=True)
    status, _ = post(think_base, body(enable_thinking=True, reasoning_effort="high", session_id=sid))
    assert status == 200
    echo = last_done(runner)["echo"]
    assert echo["enable_thinking"] is True
    assert echo["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"thinking": False}, False),
        ({"thinking": True}, True),
        ({"thinking": {"type": "enabled"}}, True),
        ({"thinking": {"type": "disabled"}}, False),
        ({"enable_thinking": False, "thinking": True}, False),
    ],
    ids=["bool-off", "bool-on", "objet-enabled", "objet-disabled", "enable-prime-sur-alias"],
)
def test_thinking_alias_reaches_runner(think_base, runner, extra, expected):
    status, _ = post(think_base, body(session_id=directive(echo_request=True), **extra))
    assert status == 200
    assert last_done(runner)["echo"]["enable_thinking"] is expected


def test_reasoning_effort_is_translated_for_the_model(serve, runner):
    base = serve(Engine(Config(), runner=runner, model_id="mistral-large-4"))
    status, _ = post(base, body(reasoning_effort="xhigh", session_id=directive(echo_request=True)))
    assert status == 200
    assert last_done(runner)["echo"]["reasoning_effort"] == "high"


@pytest.mark.parametrize(
    "extra",
    [{"enable_thinking": "oui"}, {"thinking": 1}, {"reasoning_effort": 3}],
    ids=["enable-thinking-texte", "thinking-entier", "effort-entier"],
)
def test_wrong_type_thinking_fields_are_400(think_base, extra):
    status, payload = post(think_base, body(**extra))
    assert status == 400
    assert payload["error"]["type"] == "invalid_request_error"


def test_build_response_separates_reasoning_with_splitter():
    events = [
        {"event": "token", "id": "r", "text": "<think>rai"},
        {"event": "token", "id": "r", "text": "sonnement</think>"},
        {"event": "token", "id": "r", "text": "réponse"},
        {"event": "done", "id": "r", "finish_reason": "stop", "ntoks": 3},
    ]
    out = build_response("chatcmpl-r", "m", events, 1, reasoning.Splitter(THINK_MODEL))
    message = out["choices"][0]["message"]
    assert message == {"role": "assistant", "content": "réponse", "reasoning_content": "raisonnement"}


def test_build_runner_request_mapping_and_alias():
    req = build_runner_request(
        body(thinking={"type": "disabled"}, reasoning_effort="xhigh"), "mistral-large-4"
    )
    assert req["enable_thinking"] is False
    assert req["reasoning_effort"] == "high"
    assert "reasoning_effort" not in build_runner_request(body(reasoning_effort=""))
    assert thinking_params(body(enable_thinking=True, reasoning_effort="low")) == (True, "low")
    assert thinking_params(body()) == (None, None)


# --- Alias de la reflexion et de l'effort : repli quand le champ canonique est absent ----------------


@pytest.mark.parametrize(
    "extra, expected",
    [
        ({"chat_template_kwargs": {"enable_thinking": False}}, False),
        ({"chat_template_kwargs": {"enable_thinking": True}}, True),
        ({"chat_template_kwargs": {"thinking": False}}, False),
        ({"chat_template_kwargs": {"thinking": True}}, True),
    ],
    ids=["ctk-enable-thinking-off", "ctk-enable-thinking-on", "ctk-thinking-off", "ctk-thinking-on"],
)
def test_chat_template_thinking_alias_reaches_runner(think_base, runner, extra, expected):
    status, _ = post(think_base, body(session_id=directive(echo_request=True), **extra))
    assert status == 200
    assert last_done(runner)["echo"]["enable_thinking"] is expected


@pytest.mark.parametrize(
    "extra",
    [{"reasoning": {"effort": "low"}}, {"chat_template_kwargs": {"reasoning_effort": "low"}}],
    ids=["reasoning-effort", "ctk-reasoning-effort"],
)
def test_reasoning_effort_alias_reaches_runner(think_base, runner, extra):
    status, _ = post(think_base, body(session_id=directive(echo_request=True), **extra))
    assert status == 200
    assert last_done(runner)["echo"]["reasoning_effort"] == "low"


def test_canonical_thinking_beats_alias(think_base, runner):
    extra = {"enable_thinking": False, "chat_template_kwargs": {"enable_thinking": True}}
    status, _ = post(think_base, body(session_id=directive(echo_request=True), **extra))
    assert status == 200
    assert last_done(runner)["echo"]["enable_thinking"] is False


def test_canonical_effort_beats_alias(think_base, runner):
    extra = {"reasoning_effort": "high", "reasoning": {"effort": "low"}}
    status, _ = post(think_base, body(session_id=directive(echo_request=True), **extra))
    assert status == 200
    assert last_done(runner)["echo"]["reasoning_effort"] == "high"


def test_empty_canonical_effort_falls_back_to_alias(think_base, runner):
    extra = {"reasoning_effort": "", "reasoning": {"effort": "medium"}}
    status, _ = post(think_base, body(session_id=directive(echo_request=True), **extra))
    assert status == 200
    assert last_done(runner)["echo"]["reasoning_effort"] == "medium"


@pytest.mark.parametrize(
    "extra",
    [{"reasoning": {"effort": 3}}, {"chat_template_kwargs": {"reasoning_effort": ["low"]}}],
    ids=["reasoning-effort-entier", "ctk-reasoning-effort-liste"],
)
def test_wrong_type_effort_alias_is_400_like_canonical(think_base, extra):
    status, payload = post(think_base, body(**extra))
    assert status == 400
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["message"] == "reasoning_effort : une chaine attendue"


def test_thinking_alias_with_wrong_type_is_ignored():
    # Un alias mal type ne remplace pas le reglage par defaut : il n'est pas lu (comme OdyssAI-X).
    assert (
        build_runner_request(body(chat_template_kwargs={"enable_thinking": "oui"})).get("enable_thinking")
        is None
    )


def test_thinking_params_see_the_alias_effort_and_thinking():
    assert thinking_params(
        body(chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "low"})
    ) == (
        True,
        "low",
    )


# --- images : modele vision et URI data: -----------------------------------------------------------

IMAGE = "data:image/png;base64,iVBORw0KGgo="


def image_messages(url: str = IMAGE) -> list:
    content = [{"type": "text", "text": "Quelle couleur ?"}, {"type": "image_url", "image_url": {"url": url}}]
    return [{"role": "user", "content": content}]


def vision_base(runner, serve, vision: bool) -> str:
    """Serveur sur le faux runner, avec ou sans modele vision (drapeau pose sur l'Engine)."""
    engine = Engine(Config(), runner=runner, model_id=MODEL_ID)
    engine.vision = vision
    return serve(engine)


def test_image_uris_reads_user_parts_in_order_and_leaves_messages_alone():
    messages = [
        {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}}]},
        {"role": "assistant", "content": [{"type": "image_url", "image_url": "http://ignore.test/z.png"}]},
        {"role": "user", "content": [{"type": "input_image", "image_url": "data:image/jpeg;base64,B"}]},
        {"role": "user", "content": "texte seul"},
    ]
    before = json.loads(json.dumps(messages))
    assert chat.image_uris(messages) == ["data:image/png;base64,A", "data:image/jpeg;base64,B"]
    assert messages == before


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_url", "image_url": {"url": "https://exemple.test/a.png"}},
        {"type": "image_url", "image_url": "file:///tmp/a.png"},
        {"type": "image_url", "image_url": {}},
    ],
)
def test_image_uris_refuses_anything_but_a_data_uri(part):
    with pytest.raises(BadRequest, match="data:"):
        chat.image_uris([{"role": "user", "content": [part]}])


def test_image_on_text_only_model_is_400_and_nothing_reaches_the_runner(runner, serve):
    base = vision_base(runner, serve, False)
    status, payload = post(base, body(messages=image_messages(), session_id=directive(n_tokens=1)))
    assert status == 400
    assert payload["error"]["type"] == "invalid_request_error"
    assert payload["error"]["message"] == "ce modèle ne lit pas les images"
    assert not any(e.get("event") == "done" for e in runner.events)


def test_http_image_url_is_400_even_on_a_vision_model(runner, serve):
    base = vision_base(runner, serve, True)
    status, payload = post(
        base, body(messages=image_messages("http://exemple.test/a.png"), session_id=directive(n_tokens=1))
    )
    assert status == 400
    assert "data:" in payload["error"]["message"]


def test_data_image_on_a_vision_model_reaches_the_runner_with_its_parts(runner, serve):
    base = vision_base(runner, serve, True)
    status, _ = post(
        base, body(messages=image_messages(), session_id=directive(n_tokens=2, echo_request=True))
    )
    assert status == 200
    assert last_done(runner)["echo"]["messages"] == image_messages()
