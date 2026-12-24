"""Chat completions: OpenAI request to runner request, and events to OpenAI response.

Non-streaming (`build_response`) or streaming over SSE (`stream_chunks`, `sse`).

Pure functions: no HTTP code, no access to the runner. `server.py` makes the link.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterable, Iterator

from one import reasoning

# OpenAI request fields passed through to the runner as-is, only if present and not None.
# `stream` and `stream_options` are never passed through: streaming lives in the server.
PASSTHROUGH_KEYS = ("tools", "tool_choice", "temperature", "top_p", "top_k", "min_p", "stop", "session_id")
SSE_DONE = b"data: [DONE]\n\n"
# The runner holds back the text of a tool call until the end of generation and emits `progress` instead
# (as during prefill). The stream then relays at most one keepalive per this interval, otherwise
# the client hears nothing during the whole writing of the call and drops on its inactivity timeout.
PROGRESS_CHUNK_S = 2.0
# Shape of the keepalive: an empty reasoning. An empty delta `{}` is dropped by LiteLLM (`is_chunk_non_empty`,
# v1.110.2), which only lets through a fragment without text if it carries `reasoning_content`.
PROGRESS_DELTA = {"reasoning_content": ""}


class BadRequest(Exception):
    """Invalid request. The message goes into the 400 response."""


class RunnerFailure(Exception):
    """The runner returned an error, or finished without an end event.

    `status`: 400 when the engine rejected the client's request (prompt longer than the context...),
    with its `type` and its `code`; 500 otherwise.
    """

    def __init__(self, message: str, status: int = 500, type_: str = "runner_error", code: str | None = None):
        super().__init__(message)
        self.status = status
        self.type = type_
        self.code = code

    @classmethod
    def from_event(cls, event: dict) -> RunnerFailure:
        message = str(event.get("error", "runner error"))
        if event.get("status") == 400:
            code = event.get("code")
            return cls(message, 400, str(event.get("type") or "invalid_request_error"), code and str(code))
        return cls(message)

    def body(self) -> dict:
        """OpenAI error body."""
        error = {"message": str(self), "type": self.type}
        if self.code:
            error["code"] = self.code
        return {"error": error}


def wants_stream(body: dict) -> bool:
    return body.get("stream") is True


def wants_usage(body: dict) -> bool:
    options = body.get("stream_options")
    return isinstance(options, dict) and options.get("include_usage") is True


def sse(obj: dict) -> bytes:
    """An SSE `data:` frame carrying `obj` as compact JSON."""
    return b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


def _enable_thinking(body: dict) -> bool | None:
    """`enable_thinking` (boolean), or its alias `thinking` (boolean or `{"type": "enabled"|"disabled"}`).

    Without a canonical top-level field, fall back to the aliases in `chat_template_kwargs` and `thinking`.
    The canonical one always wins if given.
    """
    if body.get("enable_thinking") is not None:
        value = body["enable_thinking"]
        if not isinstance(value, bool):
            raise BadRequest("enable_thinking: a boolean expected")
        return value
    thinking = body.get("thinking")
    if thinking is None:
        return reasoning.thinking_from_aliases(body)
    if isinstance(thinking, bool):
        return thinking
    if isinstance(thinking, dict):
        # Another type (`adaptive`) leaves the model on its default setting.
        return {"enabled": True, "disabled": False}.get(thinking.get("type"))
    raise BadRequest('thinking: a boolean, or an object {"type": "enabled" | "disabled"} expected')


def _reasoning_effort(body: dict) -> str | None:
    """Raw `reasoning_effort`, as requested; otherwise its alias, validated the same way.

    Empty string: absent (the canonical value therefore leaves room for the alias).
    """
    value = body.get("reasoning_effort")
    if value in (None, ""):
        value = reasoning.effort_from_aliases(body)
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise BadRequest("reasoning_effort: a string is expected")
    return value


def thinking_params(body: dict, model: str | None = None) -> tuple[bool | None, str | None]:
    """(enable_thinking, raw reasoning_effort) read like `build_runner_request`, for the `Splitter`."""
    return reasoning.resolve_thinking(model, _enable_thinking(body)), _reasoning_effort(body)


def build_runner_request(body: dict, model: str | None = None) -> dict:
    """Validate the body of a chat request and build the runner's `gen` command.

    `model`: name of the loaded model, to translate `reasoning_effort` into its vocabulary.
    """
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages: a non-empty list is required")
    req: dict = {"id": "chatcmpl-" + uuid.uuid4().hex, "messages": messages}
    for key in PASSTHROUGH_KEYS:
        if body.get(key) is not None:
            req[key] = body[key]
    max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_completion_tokens")
    if max_tokens is not None:
        req["max_tokens"] = max_tokens
    enable_thinking = reasoning.resolve_thinking(model, _enable_thinking(body))
    if enable_thinking is not None:
        req["enable_thinking"] = enable_thinking
    effort = reasoning.map_effort(model, _reasoning_effort(body), enable_thinking)
    if effort is not None and effort != "":
        req["reasoning_effort"] = effort
    return req


# Image part types of a `user` message: the URL is in `image_url`, object `{"url": ...}` or string.
IMAGE_PART_TYPES = ("image_url", "input_image")


def image_uris(messages: list) -> list[str]:
    """URIs of the image parts of `user` messages, in order. Does not modify the messages.

    Raises `BadRequest` for an image that is not a `data:` URI (no downloading).
    """
    uris: list[str] = []
    for message in messages:
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if not isinstance(part, dict) or part.get("type") not in IMAGE_PART_TYPES:
                continue
            ref = part.get("image_url")
            url = ref.get("url") if isinstance(ref, dict) else ref
            if not isinstance(url, str) or not url.startswith("data:"):
                raise BadRequest("image: only a data: URI is accepted")
            uris.append(url)
    return uris


def _split(splitter, text: str) -> tuple[str, str]:
    """(reasoning, content) of a text. Without splitter: everything is the answer."""
    if splitter is None:
        return "", text
    return splitter.feed(text)


def _token_parts(event: dict, splitter) -> tuple[str, str]:
    """(reasoning, content) of a `token` event: already separated (Splash) or split by `splitter`."""
    if "reasoning" in event or "content" in event:
        return str(event.get("reasoning") or ""), str(event.get("content") or "")
    return _split(splitter, event.get("text") or "")


def _flush(splitter) -> tuple[str, str]:
    """(reasoning, content) of the remainder. Without splitter: nothing."""
    if splitter is None:
        return "", ""
    return splitter.flush()


def build_response(request_id: str, model: str, events: Iterable[dict], created: int, splitter=None) -> dict:
    """Consume the runner events up to the terminal one and return a `chat.completion` response.

    `splitter`: separates the reasoning (`reasoning_content`) from the answer (`content`). None: unchanged.
    """
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    for event in events:
        kind = event.get("event")
        if kind == "token":
            reasoning_text, content_text = _token_parts(event, splitter)
            reasoning_parts.append(reasoning_text)
            content_parts.append(content_text)
        elif kind == "error":
            raise RunnerFailure.from_event(event)
        elif kind == "done":
            reasoning_text, content_text = _flush(splitter)
            reasoning_parts.append(reasoning_text)
            content_parts.append(content_text)
            return _completion(
                request_id,
                model,
                "".join(content_parts),
                "".join(reasoning_parts),
                event,
                created,
            )
    raise RunnerFailure("the runner did not return an end")


def stream_chunks(
    request_id: str,
    model: str,
    events: Iterable[dict],
    created: int,
    include_usage: bool,
    splitter=None,
    clock=time.monotonic,
) -> Iterator[dict]:
    """Yields the `chat.completion.chunk` fragments to send, in order: role, tokens, tool calls,
    final fragment, optional usage. On runner error (or end without terminal), yields a single
    `{"error": ...}` object and stops.

    `splitter`: each token yields at most one `reasoning_content` fragment, then one `content` fragment.
    A runner `tool_delta` yields a `tool_calls` fragment. A `progress` yields a `PROGRESS_DELTA` fragment,
    at most one per `PROGRESS_CHUNK_S` without text.
    """
    yield _envelope(
        "chat.completion.chunk", request_id, model, created, [_choice({"role": "assistant", "content": ""})]
    )
    last = clock()
    for event in events:
        kind = event.get("event")
        if kind == "token":
            reasoning_text, content_text = _token_parts(event, splitter)
            if reasoning_text or content_text:
                last = clock()
            yield from _delta_chunks(request_id, model, created, reasoning_text, content_text)
        elif kind == "tool_delta":
            # Tool call as it is generated: the runner already gives the OpenAI shape of the delta.
            last = clock()
            yield _envelope(
                "chat.completion.chunk",
                request_id,
                model,
                created,
                [_choice({"tool_calls": [event["call"]]})],
            )
        elif kind == "progress":
            if clock() - last >= PROGRESS_CHUNK_S:
                last = clock()
                yield _envelope(
                    "chat.completion.chunk", request_id, model, created, [_choice(PROGRESS_DELTA)]
                )
        elif kind == "error":
            yield RunnerFailure.from_event(event).body()
            return
        elif kind == "done":
            reasoning_text, content_text = _flush(splitter)
            yield from _delta_chunks(request_id, model, created, reasoning_text, content_text)
            yield from _tail_chunks(request_id, model, event, created, include_usage)
            return
    yield RunnerFailure("the runner did not return an end").body()


def _delta_chunks(
    request_id: str, model: str, created: int, reasoning_text: str, content_text: str
) -> Iterator[dict]:
    """Text fragments: reasoning first, then the answer. Nothing for empty text."""
    if reasoning_text:
        yield _envelope(
            "chat.completion.chunk",
            request_id,
            model,
            created,
            [_choice({"reasoning_content": reasoning_text})],
        )
    if content_text:
        yield _envelope(
            "chat.completion.chunk", request_id, model, created, [_choice({"content": content_text})]
        )


def _tail_chunks(
    request_id: str, model: str, done: dict, created: int, include_usage: bool
) -> Iterator[dict]:
    tool_calls = done.get("tool_calls")
    # The first calls have already been sent in full via `tool_delta`: only the others remain to send.
    streamed = int(done.get("tool_calls_streamed") or 0)
    indexed = [{"index": i, **call} for i, call in enumerate(tool_calls or [])][streamed:]
    if indexed:
        yield _envelope(
            "chat.completion.chunk", request_id, model, created, [_choice({"tool_calls": indexed})]
        )
    finish_reason = "tool_calls" if tool_calls else (done.get("finish_reason") or "stop")
    yield _envelope("chat.completion.chunk", request_id, model, created, [_choice({}, finish_reason)])
    if include_usage:
        usage_chunk = _envelope("chat.completion.chunk", request_id, model, created, [])
        usage_chunk["usage"] = _usage(done)
        yield usage_chunk


def _choice(delta: dict, finish_reason: str | None = None) -> dict:
    return {"index": 0, "delta": delta, "finish_reason": finish_reason}


def _envelope(obj: str, request_id: str, model: str, created: int, choices: list) -> dict:
    return {"id": request_id, "object": obj, "created": created, "model": model, "choices": choices}


def _usage(done: dict) -> dict:
    prompt_tokens = done.get("prompt_tokens", 0)
    completion_tokens = done.get("ntoks", 0)
    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        # Share of the prompt reused from the runner cache, without prefill (OpenAI shape).
        "prompt_tokens_details": {"cached_tokens": int(done.get("cached_tokens") or 0)},
    }


def _completion(
    request_id: str, model: str, content: str, reasoning_text: str, done: dict, created: int
) -> dict:
    message: dict = {"role": "assistant", "content": content}
    if reasoning_text:
        message["reasoning_content"] = reasoning_text
    finish_reason = done.get("finish_reason") or "stop"
    tool_calls = done.get("tool_calls")
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
        if not content.strip():  # whitespace-only content before the tool call does not count
            message["content"] = None
    out = _envelope(
        "chat.completion",
        request_id,
        model,
        created,
        [{"index": 0, "message": message, "finish_reason": finish_reason}],
    )
    out["usage"] = _usage(done)
    return out
