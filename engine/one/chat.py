"""Chat completions non streame : requete OpenAI vers requete du runner, et evenements vers reponse OpenAI.

Fonctions pures : aucun code HTTP, aucun acces au runner. `server.py` fait le lien.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterable

# Champs de la requete OpenAI transmis au runner tels quels, seulement s'ils sont presents et non None.
PASSTHROUGH_KEYS = ("tools", "tool_choice", "temperature", "top_p", "stop", "session_id")


class BadRequest(Exception):
    """Requete invalide. Le message part dans la reponse 400."""


class RunnerFailure(Exception):
    """Le runner a rendu une erreur, ou s'est termine sans evenement de fin."""


def build_runner_request(body: dict) -> dict:
    """Valide le corps d'une requete chat et construit la commande `gen` du runner."""
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages : une liste non vide est requise")
    if body.get("stream"):
        raise BadRequest("le streaming n'est pas encore disponible")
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


def _completion(request_id: str, model: str, content: str, done: dict, created: int) -> dict:
    message: dict = {"role": "assistant", "content": content}
    finish_reason = done.get("finish_reason") or "stop"
    tool_calls = done.get("tool_calls")
    if tool_calls:
        message["tool_calls"] = tool_calls
        finish_reason = "tool_calls"
        if not content:
            message["content"] = None
    prompt_tokens = done.get("prompt_tokens", 0)
    completion_tokens = done.get("ntoks", 0)
    return {
        "id": request_id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{"index": 0, "message": message, "finish_reason": finish_reason}],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }
