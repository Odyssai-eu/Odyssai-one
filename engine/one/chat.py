"""Chat completions : requete OpenAI vers requete du runner, et evenements vers reponse OpenAI.

Non streame (`build_response`) ou streame en SSE (`stream_chunks`, `sse`).

Fonctions pures : aucun code HTTP, aucun acces au runner. `server.py` fait le lien.
"""

from __future__ import annotations

import json
import uuid
from collections.abc import Iterable, Iterator

# Champs de la requete OpenAI transmis au runner tels quels, seulement s'ils sont presents et non None.
# `stream` et `stream_options` ne sont jamais transmis : le streaming vit dans le serveur.
PASSTHROUGH_KEYS = ("tools", "tool_choice", "temperature", "top_p", "stop", "session_id")
SSE_DONE = b"data: [DONE]\n\n"


class BadRequest(Exception):
    """Requete invalide. Le message part dans la reponse 400."""


class RunnerFailure(Exception):
    """Le runner a rendu une erreur, ou s'est termine sans evenement de fin."""


def wants_stream(body: dict) -> bool:
    return body.get("stream") is True


def wants_usage(body: dict) -> bool:
    options = body.get("stream_options")
    return isinstance(options, dict) and options.get("include_usage") is True


def sse(obj: dict) -> bytes:
    """Une trame SSE `data:` portant `obj` en JSON compact."""
    return b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


def build_runner_request(body: dict) -> dict:
    """Valide le corps d'une requete chat et construit la commande `gen` du runner."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages : une liste non vide est requise")
    req: dict = {"id": "chatcmpl-" + uuid.uuid4().hex, "messages": messages}
    for key in PASSTHROUGH_KEYS:
        if body.get(key) is not None:
            req[key] = body[key]
    max_tokens = body.get("max_tokens")
    if max_tokens is None:
        max_tokens = body.get("max_completion_tokens")
    if max_tokens is not None:
        req["max_tokens"] = max_tokens
    return req


def build_response(request_id: str, model: str, events: Iterable[dict], created: int) -> dict:
    """Consomme les evenements du runner jusqu'au terminal et rend une reponse `chat.completion`."""
    parts: list[str] = []
    for event in events:
        kind = event.get("event")
        if kind == "token":
            parts.append(event.get("text") or "")
        elif kind == "error":
            raise RunnerFailure(str(event.get("error", "erreur du runner")))
        elif kind == "done":
            return _completion(request_id, model, "".join(parts), event, created)
    raise RunnerFailure("le runner n'a pas rendu de fin")


def stream_chunks(
    request_id: str,
    model: str,
    events: Iterable[dict],
    created: int,
    include_usage: bool,
) -> Iterator[dict]:
    """Rend les fragments `chat.completion.chunk` a envoyer, dans l'ordre : role, tokens, tool calls,
    fragment final, usage eventuel. Sur erreur du runner (ou fin sans terminal), rend un seul objet
    `{"error": ...}` et s'arrete.
    """
    yield _envelope(
        "chat.completion.chunk", request_id, model, created, [_choice({"role": "assistant", "content": ""})]
    )
    for event in events:
        kind = event.get("event")
        if kind == "token":
            text = event.get("text") or ""
            if text:
                yield _envelope(
                    "chat.completion.chunk", request_id, model, created, [_choice({"content": text})]
                )
        elif kind == "error":
            yield _error_chunk(str(event.get("error", "erreur du runner")))
            return
        elif kind == "done":
            yield from _tail_chunks(request_id, model, event, created, include_usage)
            return
    yield _error_chunk("le runner n'a pas rendu de fin")


def _tail_chunks(
    request_id: str, model: str, done: dict, created: int, include_usage: bool
) -> Iterator[dict]:
    tool_calls = done.get("tool_calls")
    if tool_calls:
        indexed = [{"index": i, **call} for i, call in enumerate(tool_calls)]
        yield _envelope(
            "chat.completion.chunk", request_id, model, created, [_choice({"tool_calls": indexed})]
        )
    finish_reason = "tool_calls" if tool_calls else (done.get("finish_reason") or "stop")
    yield _envelope("chat.completion.chunk", request_id, model, created, [_choice({}, finish_reason)])
    if include_usage:
        usage_chunk = _envelope("chat.completion.chunk", request_id, model, created, [])
        usage_chunk["usage"] = _usage(done)
        yield usage_chunk


def _error_chunk(message: str) -> dict:
    return {"error": {"message": message, "type": "runner_error"}}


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
    }


def _completion(request_id: str, model: str, content: str, done: dict, created: int) -> dict:
    message: dict = {"role": "assistant", "content": content}
    finish_reason = done.get("finish_reason") or "stop"
    tool_calls = done.get("tool_calls")
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
        if not content:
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
