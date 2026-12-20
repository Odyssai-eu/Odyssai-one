"""Chat completions : requete OpenAI vers requete du runner, et evenements vers reponse OpenAI.

Non streame (`build_response`) ou streame en SSE (`stream_chunks`, `sse`).

Fonctions pures : aucun code HTTP, aucun acces au runner. `server.py` fait le lien.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterable, Iterator

from one import reasoning

# Champs de la requete OpenAI transmis au runner tels quels, seulement s'ils sont presents et non None.
# `stream` et `stream_options` ne sont jamais transmis : le streaming vit dans le serveur.
PASSTHROUGH_KEYS = ("tools", "tool_choice", "temperature", "top_p", "top_k", "min_p", "stop", "session_id")
SSE_DONE = b"data: [DONE]\n\n"
# Le runner retient le texte d'un appel d'outil jusqu'a la fin de la generation et emet `progress` a la
# place (comme pendant le prefill). Le flux relaie alors au plus un signe de vie par cet intervalle, sinon
# le client n'entend rien pendant toute l'ecriture de l'appel et coupe sur son delai d'inactivite.
PROGRESS_CHUNK_S = 2.0
# Forme du signe de vie : une reflexion vide. Un delta `{}` est jete par LiteLLM (`is_chunk_non_empty`,
# v1.110.2), qui ne laisse passer un fragment sans texte que s'il porte `reasoning_content`.
PROGRESS_DELTA = {"reasoning_content": ""}


class BadRequest(Exception):
    """Requete invalide. Le message part dans la reponse 400."""


class RunnerFailure(Exception):
    """Le runner a rendu une erreur, ou s'est termine sans evenement de fin.

    `status` : 400 quand le moteur a refuse la requete du client (prompt plus long que le contexte...),
    avec son `type` et son `code` ; 500 sinon.
    """

    def __init__(self, message: str, status: int = 500, type_: str = "runner_error", code: str | None = None):
        super().__init__(message)
        self.status = status
        self.type = type_
        self.code = code

    @classmethod
    def from_event(cls, event: dict) -> RunnerFailure:
        message = str(event.get("error", "erreur du runner"))
        if event.get("status") == 400:
            code = event.get("code")
            return cls(message, 400, str(event.get("type") or "invalid_request_error"), code and str(code))
        return cls(message)

    def body(self) -> dict:
        """Corps d'erreur OpenAI."""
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
    """Une trame SSE `data:` portant `obj` en JSON compact."""
    return b"data: " + json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


def _enable_thinking(body: dict) -> bool | None:
    """`enable_thinking` (booleen), ou son alias `thinking` (booleen ou `{"type": "enabled"|"disabled"}`).

    Sans champ canonique de premier niveau, repli sur les alias de `chat_template_kwargs` et de `thinking`.
    Le canonique gagne toujours s'il est donne.
    """
    if body.get("enable_thinking") is not None:
        value = body["enable_thinking"]
        if not isinstance(value, bool):
            raise BadRequest("enable_thinking : un booleen attendu")
        return value
    thinking = body.get("thinking")
    if thinking is None:
        return reasoning.thinking_from_aliases(body)
    if isinstance(thinking, bool):
        return thinking
    if isinstance(thinking, dict):
        # Un autre type (`adaptive`) laisse le modele sur son reglage par defaut.
        return {"enabled": True, "disabled": False}.get(thinking.get("type"))
    raise BadRequest('thinking : un booleen, ou un objet {"type": "enabled" | "disabled"} attendu')


def _reasoning_effort(body: dict) -> str | None:
    """`reasoning_effort` brut, tel que demande ; sinon son alias, validé de la même façon.

    Chaine vide : absent (le canonique vide laisse donc la place a l'alias).
    """
    value = body.get("reasoning_effort")
    if value in (None, ""):
        value = reasoning.effort_from_aliases(body)
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise BadRequest("reasoning_effort : une chaine attendue")
    return value


def thinking_params(body: dict, model: str | None = None) -> tuple[bool | None, str | None]:
    """(enable_thinking, reasoning_effort brut) lus comme `build_runner_request`, pour le `Splitter`."""
    return reasoning.resolve_thinking(model, _enable_thinking(body)), _reasoning_effort(body)


def build_runner_request(body: dict, model: str | None = None) -> dict:
    """Valide le corps d'une requete chat et construit la commande `gen` du runner.

    `model` : nom du modele charge, pour traduire `reasoning_effort` dans son vocabulaire.
    """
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
    enable_thinking = reasoning.resolve_thinking(model, _enable_thinking(body))
    if enable_thinking is not None:
        req["enable_thinking"] = enable_thinking
    effort = reasoning.map_effort(model, _reasoning_effort(body), enable_thinking)
    if effort is not None and effort != "":
        req["reasoning_effort"] = effort
    return req


# Types de partie image d'un message `user` : l'URL est dans `image_url`, objet `{"url": ...}` ou chaine.
IMAGE_PART_TYPES = ("image_url", "input_image")


def image_uris(messages: list) -> list[str]:
    """URI des parties image des messages `user`, dans l'ordre. Ne modifie pas les messages.

    Leve `BadRequest` pour une image qui n'est pas une URI `data:` (pas de telechargement).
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
                raise BadRequest("image : seule une URI data: est acceptee")
            uris.append(url)
    return uris


def _split(splitter, text: str) -> tuple[str, str]:
    """(reasoning, content) d'un texte. Sans splitter : tout est reponse."""
    if splitter is None:
        return "", text
    return splitter.feed(text)


def _token_parts(event: dict, splitter) -> tuple[str, str]:
    """(reasoning, content) d'un evenement `token` : deja separe (Splash) ou decoupe par `splitter`."""
    if "reasoning" in event or "content" in event:
        return str(event.get("reasoning") or ""), str(event.get("content") or "")
    return _split(splitter, event.get("text") or "")


def _flush(splitter) -> tuple[str, str]:
    """(reasoning, content) du reliquat. Sans splitter : rien."""
    if splitter is None:
        return "", ""
    return splitter.flush()


def build_response(request_id: str, model: str, events: Iterable[dict], created: int, splitter=None) -> dict:
    """Consomme les evenements du runner jusqu'au terminal et rend une reponse `chat.completion`.

    `splitter` : sépare la réflexion (`reasoning_content`) de la réponse (`content`). None : inchangé.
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
    raise RunnerFailure("le runner n'a pas rendu de fin")


def stream_chunks(
    request_id: str,
    model: str,
    events: Iterable[dict],
    created: int,
    include_usage: bool,
    splitter=None,
    clock=time.monotonic,
) -> Iterator[dict]:
    """Rend les fragments `chat.completion.chunk` a envoyer, dans l'ordre : role, tokens, tool calls,
    fragment final, usage eventuel. Sur erreur du runner (ou fin sans terminal), rend un seul objet
    `{"error": ...}` et s'arrete.

    `splitter` : chaque token donne au plus un fragment `reasoning_content`, puis un fragment `content`.
    Un `tool_delta` du runner donne un fragment `tool_calls`. Un `progress` donne un fragment
    `PROGRESS_DELTA`, au plus un par `PROGRESS_CHUNK_S` sans texte.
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
            # Appel d'outil au fil de sa generation : le runner donne deja la forme OpenAI du delta.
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
    yield RunnerFailure("le runner n'a pas rendu de fin").body()


def _delta_chunks(
    request_id: str, model: str, created: int, reasoning_text: str, content_text: str
) -> Iterator[dict]:
    """Fragments de texte : la reflexion d'abord, puis la reponse. Rien pour un texte vide."""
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
    # Les premiers appels sont deja partis en entier par `tool_delta` : seuls les autres restent a envoyer.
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
        # Part du prompt reprise du cache du runner, sans preremplissage (forme OpenAI).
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
        if not content.strip():  # un contenu fait de blancs avant l'appel d'outil ne compte pas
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
