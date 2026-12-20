"""Messages Anthropic : requete Anthropic vers corps OpenAI, evenements du runner vers message Anthropic.

Fonctions pures : aucun code HTTP, aucun acces au runner. `server.py` fait le lien.
Le corps converti passe ensuite par `chat.build_runner_request`, comme une requete OpenAI.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterable, Iterator

from one.chat import PROGRESS_CHUNK_S, BadRequest, RunnerFailure

__all__ = [
    "BadRequest",
    "RunnerFailure",
    "build_message",
    "error_body",
    "message_id",
    "sse",
    "stop_reason",
    "stream_events",
    "to_chat_body",
]

TOOL_CHOICES = {"auto": "auto", "any": "required", "none": "none"}


def message_id() -> str:
    return "msg_" + uuid.uuid4().hex


def error_body(type_: str, message: str) -> dict:
    return {"type": "error", "error": {"type": type_, "message": message}}


def failure_body(failure: RunnerFailure) -> dict:
    """Corps Anthropic d'une erreur du runner : `invalid_request_error` si le moteur a refuse la requete."""
    return error_body("invalid_request_error" if failure.status == 400 else "api_error", str(failure))


def sse(event: str, data: dict) -> bytes:
    """Une trame SSE nommee : `event:` puis `data:` en JSON compact."""
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n".encode()


# --- requete : Anthropic vers OpenAI ----------------------------------------------------------


def to_chat_body(body: dict) -> dict:
    """Corps OpenAI equivalent a une requete `/v1/messages`. Leve `BadRequest` si elle est invalide."""
    max_tokens = body.get("max_tokens")
    if not _is_int(max_tokens) or max_tokens <= 0:
        raise BadRequest("max_tokens : un entier superieur a 0 est requis")
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        raise BadRequest("messages : une liste non vide est requise")

    out: list[dict] = []
    system = _system(body.get("system"))
    if system is not None:
        out.append({"role": "system", "content": system})
    for message in messages:
        out.extend(_message(message))

    chat: dict = {"messages": out, "max_tokens": max_tokens}
    if "tools" in body:
        chat["tools"] = _tools(body["tools"])
    if "tool_choice" in body:
        chat["tool_choice"] = _tool_choice(body["tool_choice"])
    for key in ("temperature", "top_p", "stream", "thinking"):
        if key in body:
            chat[key] = body[key]
    if "stop_sequences" in body:
        stop = body["stop_sequences"]
        if not isinstance(stop, list) or not all(isinstance(s, str) for s in stop):
            raise BadRequest("stop_sequences : une liste de chaines attendue")
        chat["stop"] = stop
    return chat


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _system(system) -> str | None:
    if system is None:
        return None
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        return "\n\n".join(_text_block(block, "system") for block in system)
    raise BadRequest("system : une chaine ou une liste de blocs texte attendue")


def _text_block(block, where: str) -> str:
    if not isinstance(block, dict) or block.get("type") != "text" or not isinstance(block.get("text"), str):
        raise BadRequest(f"{where} : un bloc texte attendu")
    return block["text"]


def _message(message) -> list[dict]:
    """Messages OpenAI issus d'un message Anthropic : `tool` d'abord, puis le message lui-meme."""
    if not isinstance(message, dict):
        raise BadRequest("messages : chaque message doit etre un objet")
    role = message.get("role")
    if role not in ("user", "assistant"):
        raise BadRequest(f"role : user ou assistant attendu, recu {role!r}")
    content = message.get("content")
    if isinstance(content, str):
        return [{"role": role, "content": content}]
    if not isinstance(content, list):
        raise BadRequest("content : une chaine ou une liste de blocs attendue")

    texts: list[str] = []
    parts: list[dict] = []  # texte et images d'un message user, dans l'ordre des blocs
    images = False
    tool_calls: list[dict] = []
    tool_results: list[dict] = []
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "text":
            texts.append(_text_block(block, "content"))
            parts.append({"type": "text", "text": texts[-1]})
        elif kind == "image" and role == "user":
            parts.append(_image(block))
            images = True
        elif kind == "tool_use" and role == "assistant":
            tool_calls.append(_tool_use(block))
        elif kind == "tool_result" and role == "user":
            tool_results.append(_tool_result(block))
        elif kind in ("thinking", "redacted_thinking"):
            continue  # reflexion d'un tour precedent : pas reenvoyee au modele
        else:
            raise BadRequest(f"bloc de type non pris en charge dans un message {role} : {kind!r}")

    if role == "assistant":
        assistant: dict = {"role": "assistant", "content": "\n\n".join(texts) if texts else None}
        if tool_calls:
            assistant["tool_calls"] = tool_calls
        return [assistant]
    out = list(tool_results)
    if images:
        out.append({"role": "user", "content": parts})
    elif texts:
        out.append({"role": "user", "content": "\n\n".join(texts)})
    return out


def _image(block: dict) -> dict:
    """Bloc image Anthropic en source base64 : partie `image_url` en URI `data:`. Autre source refusee."""
    source = block.get("source")
    if not isinstance(source, dict) or source.get("type") != "base64":
        raise BadRequest("image : seule une source base64 est acceptee")
    media, data = source.get("media_type"), source.get("data")
    if not isinstance(media, str) or not media or not isinstance(data, str) or not data:
        raise BadRequest("image : media_type et data en chaines attendus")
    return {"type": "image_url", "image_url": {"url": f"data:{media};base64,{data}"}}


def _tool_use(block: dict) -> dict:
    name = block.get("name")
    call_id = block.get("id")
    if not isinstance(name, str) or not isinstance(call_id, str):
        raise BadRequest("tool_use : id et name en chaines attendus")
    arguments = json.dumps(block.get("input", {}), ensure_ascii=False)
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def _tool_result(block: dict) -> dict:
    call_id = block.get("tool_use_id")
    if not isinstance(call_id, str):
        raise BadRequest("tool_result : tool_use_id en chaine attendu")
    content = block.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n\n".join(_text_block(part, "tool_result") for part in content)
    else:
        raise BadRequest("tool_result : content en chaine ou liste de blocs texte attendu")
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def _tools(tools) -> list[dict]:
    if not isinstance(tools, list):
        raise BadRequest("tools : une liste attendue")
    out = []
    for tool in tools:
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            raise BadRequest("tools : chaque outil a un name en chaine")
        function = {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": tool.get("input_schema", {"type": "object"}),
        }
        out.append({"type": "function", "function": function})
    return out


def _tool_choice(choice):
    if not isinstance(choice, dict):
        raise BadRequest("tool_choice : un objet attendu")
    kind = choice.get("type")
    if kind in TOOL_CHOICES:
        return TOOL_CHOICES[kind]
    if kind == "tool" and isinstance(choice.get("name"), str):
        return {"type": "function", "function": {"name": choice["name"]}}
    raise BadRequest(f"tool_choice : type non pris en charge : {kind!r}")


# --- reponse : evenements du runner vers message Anthropic -------------------------------------


def stop_reason(done: dict) -> str:
    if done.get("tool_calls"):
        return "tool_use"
    if done.get("finish_reason") == "length":
        return "max_tokens"
    return "end_turn"


def _usage(done: dict) -> dict:
    """Forme Anthropic : `input_tokens` ne compte que la part du prompt preremplie, la part reprise du
    cache du runner est dans `cache_read_input_tokens`."""
    prompt = done.get("prompt_tokens", 0) or 0
    cached = min(int(done.get("cached_tokens") or 0), prompt)
    return {
        "input_tokens": prompt - cached,
        "output_tokens": done.get("ntoks", 0),
        "cache_read_input_tokens": cached,
    }


def _input(arguments) -> dict:
    """Arguments d'un tool call (chaine JSON) en objet. `{}` si ce n'est pas un objet JSON valide."""
    if isinstance(arguments, dict):
        return arguments
    try:
        value = json.loads(arguments)
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _pieces(events: Iterable[dict], splitter) -> Iterator[tuple[str, object]]:
    """Rend ("reasoning" | "text", texte) dans l'ordre, puis ("done", evenement) ou ("error", message).
    Un `progress` du runner (texte retenu, prefill) donne ("progress", None) ; un `tool_delta`, ("tool",
    delta d'appel au format OpenAI).

    Une erreur du runner et une fin sans terminal finissent en ("error", RunnerFailure) ; rien ne leve ici.
    """
    for event in events:
        kind = event.get("event")
        if kind == "token":
            if "reasoning" in event or "content" in event:
                pair = (str(event.get("reasoning") or ""), str(event.get("content") or ""))
                yield from _split_pieces(pair)
            else:
                yield from _split_pieces(splitter.feed(event.get("text") or ""))
        elif kind == "progress":
            yield "progress", None
        elif kind == "tool_delta":
            yield "tool", event["call"]
        elif kind == "error":
            yield "error", RunnerFailure.from_event(event)
            return
        elif kind == "done":
            yield from _split_pieces(splitter.flush())
            yield "done", event
            return
    yield "error", RunnerFailure("le runner n'a pas rendu de fin")


def _split_pieces(pair: tuple[str, str]) -> Iterator[tuple[str, str]]:
    reasoning_text, content_text = pair
    if reasoning_text:
        yield "reasoning", reasoning_text
    if content_text:
        yield "text", content_text


def build_message(message_id: str, model: str | None, events: Iterable[dict], splitter) -> dict:
    """Consomme les evenements jusqu'au terminal et rend un message Anthropic complet.

    Leve `RunnerFailure` sur une erreur du runner ou une fin sans terminal.
    """
    reasoning_parts: list[str] = []
    text_parts: list[str] = []
    done: dict | None = None
    for kind, value in _pieces(events, splitter):
        if kind == "reasoning":
            reasoning_parts.append(value)
        elif kind == "text":
            text_parts.append(value)
        elif kind in ("progress", "tool"):
            continue
        elif kind == "error":
            raise value
        else:
            done = value
    assert done is not None  # _pieces finit toujours par done ou error

    content: list[dict] = []
    reasoning_text = "".join(reasoning_parts)
    if reasoning_text:
        content.append({"type": "thinking", "thinking": reasoning_text, "signature": ""})
    text = "".join(text_parts)
    tool_calls = done.get("tool_calls") or []
    if text.strip() or (text and not tool_calls):  # pas de bloc de blancs devant un appel d'outil
        content.append({"type": "text", "text": text})
    for call in tool_calls:
        function = call.get("function") or {}
        content.append(
            {
                "type": "tool_use",
                "id": call.get("id"),
                "name": function.get("name"),
                "input": _input(function.get("arguments")),
            }
        )
    return {
        "id": message_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop_reason(done),
        "stop_sequence": None,
        "usage": _usage(done),
    }


class _Blocks:
    """Blocs de contenu d'un flux : un seul ouvert a la fois, indices croissants depuis 0."""

    def __init__(self) -> None:
        self.next_index = 0
        self.kind: str | None = None  # "thinking" | "text" | "tool:<index>" | None (aucun bloc ouvert)
        self.open_index = -1

    def switch(self, kind: str) -> Iterator[tuple[str, dict]]:
        """Ouvre un bloc `kind` ; ferme d'abord le bloc ouvert, s'il n'est pas deja de ce type."""
        if self.kind == kind:
            return
        yield from self.close()
        index = self.next_index
        self.next_index += 1
        self.kind, self.open_index = kind, index
        if kind == "thinking":
            block = {"type": "thinking", "thinking": "", "signature": ""}
        else:
            block = {"type": "text", "text": ""}
        yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}

    def tool(self, call: dict) -> Iterator[tuple[str, dict]]:
        """Delta d'un appel d'outil en cours : ouvre son bloc `tool_use` a son premier delta, puis
        envoie le fragment d'arguments."""
        kind = f"tool:{call['index']}"
        function = call.get("function") or {}
        if self.kind != kind:
            yield from self.close()
            index = self.next_index
            self.next_index += 1
            self.kind, self.open_index = kind, index
            block = {"type": "tool_use", "id": call.get("id"), "name": function.get("name"), "input": {}}
            yield (
                "content_block_start",
                {"type": "content_block_start", "index": index, "content_block": block},
            )
        fragment = function.get("arguments") or ""
        if fragment:
            delta = {"type": "input_json_delta", "partial_json": fragment}
            yield (
                "content_block_delta",
                {"type": "content_block_delta", "index": self.open_index, "delta": delta},
            )

    def close(self) -> Iterator[tuple[str, dict]]:
        if self.kind is None:
            return
        yield "content_block_stop", {"type": "content_block_stop", "index": self.open_index}
        self.kind, self.open_index = None, -1

    def whole_block(self, block: dict, delta: dict | None) -> Iterator[tuple[str, dict]]:
        """Bloc entier (tool_use) : ferme le bloc ouvert, puis start, delta eventuel, stop."""
        yield from self.close()
        index = self.next_index
        self.next_index += 1
        yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
        if delta is not None:
            yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": delta}
        yield "content_block_stop", {"type": "content_block_stop", "index": index}


def stream_events(
    message_id: str, model: str | None, events: Iterable[dict], splitter, clock=time.monotonic
) -> Iterator[tuple[str, dict]]:
    """Couples (nom d'evenement, donnees) d'une reponse Anthropic en streaming, dans l'ordre du protocole.

    Un `progress` du runner donne un `ping`, au plus un par `chat.PROGRESS_CHUNK_S` sans texte.

    Sur erreur du runner (ou fin sans terminal) : le bloc ouvert est ferme, puis un evenement `error`,
    et le flux s'arrete sans `message_delta` ni `message_stop`.
    """
    yield (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": model,
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 0, "output_tokens": 0},
            },
        },
    )
    blocks = _Blocks()
    last = clock()
    for kind, value in _pieces(events, splitter):
        if kind == "progress":
            if clock() - last >= PROGRESS_CHUNK_S:
                last = clock()
                yield "ping", {"type": "ping"}
            continue
        last = clock()
        if kind == "tool":
            yield from blocks.tool(value)
            continue
        if kind == "reasoning":
            yield from blocks.switch("thinking")
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": blocks.open_index,
                    "delta": {"type": "thinking_delta", "thinking": value},
                },
            )
        elif kind == "text":
            yield from blocks.switch("text")
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": blocks.open_index,
                    "delta": {"type": "text_delta", "text": value},
                },
            )
        elif kind == "error":
            yield from blocks.close()
            yield "error", failure_body(value)
            return
        else:
            done = value
            yield from blocks.close()
            for call in (done.get("tool_calls") or [])[int(done.get("tool_calls_streamed") or 0) :]:
                function = call.get("function") or {}
                block = {"type": "tool_use", "id": call.get("id"), "name": function.get("name"), "input": {}}
                delta = {"type": "input_json_delta", "partial_json": function.get("arguments") or "{}"}
                yield from blocks.whole_block(block, delta)
            yield (
                "message_delta",
                {
                    "type": "message_delta",
                    "delta": {"stop_reason": stop_reason(done), "stop_sequence": None},
                    "usage": _usage(done),
                },
            )
            yield "message_stop", {"type": "message_stop"}
