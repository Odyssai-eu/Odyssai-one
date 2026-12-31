"""HTTP routing and JSON serialization. No state here: it lives in `Engine`.

Adding a route = one line in `ROUTES`, plus the function that implements it.
The `/admin/*` routes only respond to loopback calls (see `_is_loopback`).
"""

from __future__ import annotations

import argparse
import base64
import hmac
import json
import os
import queue
import secrets
import struct
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

from one import (
    VERSION,
    anthropic,
    chat,
    discovery,
    dispatch,
    models,
    reasoning,
    sync_master,
    sync_replica,
    sysinfo,
)
from one.app import (
    BadCode,
    BadSession,
    Busy,
    DecisionModelLoaded,
    EmbeddingsNotLoaded,
    Engine,
    LoadRefused,
    NotInDecisionMode,
    PairingClosed,
    Stopped,
    TooLarge,
    UntrustedCode,
    is_loopback,
)
from one.cluster_auth import JoinFailed, parse_public, verify
from one.config import MODES, ROLES, default_path
from one.config import load as load_config
from one.decision import DecisionError
from one.download import DownloadBusy
from one.supervisor import RunnerError


def send_json(handler: RequestHandler, status: int, obj: Any, headers: dict[str, str] | None = None) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    for name, value in (headers or {}).items():
        handler.send_header(name, value)
    handler.end_headers()
    handler.wfile.write(body)


def send_error_json(handler: RequestHandler, status: int, type_: str, message: str) -> None:
    send_json(handler, status, {"error": {"message": message, "type": type_}})


# Alias kept under this name: `_handle` and the tests go through it.
_is_loopback = is_loopback


def _presented_keys(handler: RequestHandler) -> list[str]:
    """Keys presented by the client: `Authorization: Bearer <key>` and/or `x-api-key: <key>`."""
    keys = []
    scheme, _, token = (handler.headers.get("Authorization") or "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        keys.append(token.strip())
    x_key = handler.headers.get("x-api-key")
    if x_key and x_key.strip():
        keys.append(x_key.strip())
    return keys


def _key_matches(handler: RequestHandler, expected: str) -> bool:
    """Constant-time comparison, on bytes. Never `==`."""
    want = expected.encode("utf-8")
    return any(hmac.compare_digest(got.encode("utf-8"), want) for got in _presented_keys(handler))


def _send_unauthorized(handler: RequestHandler, path: str) -> None:
    """401 in the format of the route family: Anthropic for /v1/messages, OpenAI otherwise."""
    message = "missing or invalid API key"
    headers = {"WWW-Authenticate": "Bearer"}
    if path == "/v1/messages":
        send_json(handler, 401, anthropic.error_body("authentication_error", message), headers)
    else:
        send_json(handler, 401, {"error": {"message": message, "type": "invalid_api_key"}}, headers)


def _health(handler: RequestHandler) -> None:
    send_json(handler, 200, {"status": "ok", "version": VERSION, "build": sysinfo.build()})


def _status(handler: RequestHandler) -> None:
    """Node state for a remote dashboard: behind the API key like any `/v1/*`."""
    send_json(handler, 200, handler.server.engine.status())


def _models(handler: RequestHandler) -> None:
    send_json(handler, 200, {"object": "list", "data": handler.server.engine.models()})


def _admin_state(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.state())


def _succeeded(status: int | None) -> bool:
    return status is not None and 200 <= status < 300


def _admin_models_local(handler: RequestHandler) -> None:
    send_json(handler, 200, {"models": handler.server.engine.local_models()})


def _admin_config_get(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.public_config())


def _admin_api_key_get(handler: RequestHandler) -> None:
    """The API key in plain text, so the app can show it to the user. Loopback only."""
    send_json(handler, 200, {"api_key": handler.server.engine.config.api_key})


def _admin_api_key_new(handler: RequestHandler) -> None:
    """Draws a new API key, saves it and returns it. The old one stops working immediately."""
    key = secrets.token_urlsafe(32)
    handler.server.engine.update_config(api_key=key)
    send_json(handler, 200, {"api_key": key})


# Only settings modifiable by POST /admin/config.
CONFIG_KEYS = ("autoload", "publish", "api_key", "models_dir", "batch")


def _admin_config_set(handler: RequestHandler) -> None:
    body = handler.body or {}
    for key in body:
        if key not in CONFIG_KEYS:
            message = f"unknown or non-modifiable setting: {key}"
            send_error_json(handler, 400, "invalid_request_error", message)
            return
    # Full validation in Engine.update_config: a rejected value changes nothing.
    try:
        handler.server.engine.update_config(**body)
    except ValueError as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    send_json(handler, 200, handler.server.engine.public_config())


def _admin_load(handler: RequestHandler) -> None:
    body = handler.body or {}
    model = body.get("model")
    if not isinstance(model, str):
        send_error_json(handler, 400, "invalid_request_error", "model: id or folder path required")
        return
    force = body.get("force", False)
    if not isinstance(force, bool):
        send_error_json(handler, 400, "invalid_request_error", "force: a boolean expected")
        return
    allow_code = body.get("allow_code", False)
    if not isinstance(allow_code, bool):
        send_error_json(handler, 400, "invalid_request_error", "allow_code: a boolean expected")
        return
    _start_load(handler, model, force, allow_code)


def _start_load(
    handler: RequestHandler, model: str, force: bool, allow_code: bool, batch: bool | None = None
) -> None:
    """Starts a load: 202 if accepted, error codes common to `/admin/load` and `/cluster/load`.

    `batch` None: the server's `config.batch` setting; a boolean forces it for this load.
    """
    try:
        model_id = handler.server.engine.load(model, force=force, allow_code=allow_code, batch=batch)
    except ValueError as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    except UntrustedCode as err:
        send_json(
            handler,
            428,
            {
                "error": {
                    "type": "untrusted_model_code",
                    "message": str(err),
                    "files": err.files,
                }
            },
        )
        return
    except TooLarge as err:
        send_json(
            handler,
            422,
            {
                "error": {
                    "type": "model_too_large",
                    "message": str(err),
                    "size_bytes": err.size_bytes,
                    "ram_bytes": err.ram_bytes,
                }
            },
        )
        return
    except LoadRefused as err:
        send_error_json(handler, 422, err.type, str(err))
        return
    send_json(handler, 202, {"status": "loading", "model": model_id})


def _admin_unload(handler: RequestHandler) -> None:
    kind = (handler.body or {}).get("kind")
    if kind not in (None, "chat", "embeddings"):
        send_error_json(handler, 400, "invalid_request_error", "kind: chat or embeddings expected")
        return
    try:
        handler.server.engine.unload(kind)
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    send_json(handler, 200, {"status": "absent"})


def _cluster_load(handler: RequestHandler) -> None:
    """Replica, signed route: loads a model from its local list (the one it just received).

    Like `/admin/load`, without `force` or `allow_code`: a model received from the master is already trusted.
    """
    engine = handler.server.engine
    if engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "only a replica loads a model received from the master")
        return
    body = handler.body or {}
    model_id = body.get("id")
    local_ids = {item["id"] for item in models.scan(engine.config.models_dir)}
    if not isinstance(model_id, str) or model_id not in local_ids:
        send_error_json(handler, 400, "invalid_request_error", "id: model from the local list required")
        return
    # Batch mode requested by the master; absent: false, the replica setting does not apply.
    batch = body.get("batch", False)
    if not isinstance(batch, bool):
        send_error_json(handler, 400, "invalid_request_error", "batch: a boolean expected")
        return
    _start_load(handler, model_id, False, False, batch)


def _cluster_unload(handler: RequestHandler) -> None:
    """Replica, signed route: unloads the model, like `/admin/unload`."""
    engine = handler.server.engine
    if engine.config.role != "replica":
        send_error_json(
            handler, 409, "not_replica", "only a replica unloads a model received from the master"
        )
        return
    try:
        engine.unload()
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    send_json(handler, 200, {"status": "absent"})


def _admin_cancel(handler: RequestHandler) -> None:
    handler.server.engine.cancel((handler.body or {}).get("id"))
    send_json(handler, 200, {"status": "ok"})


def _admin_stop(handler: RequestHandler) -> None:
    handler.server.engine.stop()
    send_json(handler, 200, {"server": "stopped"})


def _admin_start(handler: RequestHandler) -> None:
    handler.server.engine.start()
    send_json(handler, 200, {"server": "running"})


def _admin_downloads(handler: RequestHandler) -> None:
    send_json(handler, 200, {"downloads": handler.server.engine.downloads.list()})


def _admin_peers(handler: RequestHandler) -> None:
    send_json(handler, 200, {"peers": handler.server.engine.peers()})


def _admin_activity(handler: RequestHandler) -> None:
    try:
        since = int(handler.query.get("since", "0"))
    except ValueError:
        send_error_json(handler, 400, "invalid_request_error", "since: an integer expected")
        return
    send_json(handler, 200, {"events": handler.server.engine.activity.since(since)})


def _chat_decision_refused(handler: RequestHandler, message: str) -> None:
    send_error_json(handler, 400, "decision_model", message)


def _messages_decision_refused(handler: RequestHandler, message: str) -> None:
    send_json(handler, 400, anthropic.error_body("invalid_request_error", message))


def _open_events(
    handler: RequestHandler,
    engine: Engine,
    req: dict,
    fail: Callable[[RequestHandler, int, str, str], None] = send_error_json,
    refuse: Callable[[RequestHandler, str], None] = _chat_decision_refused,
) -> Iterator[dict] | None:
    """Opens the generation. Sends the 503 (in `fail` format) and returns None if it cannot start.

    A loaded decision model is not a generation model: `refuse` writes the 400, in the route's format.
    """
    try:
        return engine.generate(req)
    except Stopped as err:
        fail(handler, 503, "server_stopped", str(err))
    except RunnerError as err:
        fail(handler, 503, "no_model_loaded", str(err))
    except DecisionModelLoaded as err:
        refuse(handler, str(err))
    return None


def _decision_relay(handler: RequestHandler, path: str) -> None:
    """Relay for a decision route: the decision server's response, as is, or an error."""
    engine = handler.server.engine
    try:
        status, ctype, body = engine.decide(path, handler.raw_body, handler.headers.get("Content-Type"))
    except NotInDecisionMode as err:
        send_error_json(handler, 400, "not_in_decision_mode", str(err))
        return
    except Stopped as err:
        send_error_json(handler, 503, "server_stopped", str(err))
        return
    except RunnerError as err:
        send_error_json(handler, 503, "no_model_loaded", str(err))
        return
    except DecisionError as err:
        send_error_json(handler, 502, "decision_unreachable", str(err))
        return
    handler.send_response(status)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _systemone(handler: RequestHandler) -> None:
    _decision_relay(handler, "/v1/systemone")


def _evaluate(handler: RequestHandler) -> None:
    _decision_relay(handler, "/v1/evaluate")


def _anthropic_unavailable(handler: RequestHandler, status: int, type_: str, message: str) -> None:
    """503 for a stop or a missing model, in Anthropic format: `overloaded_error` in both cases."""
    send_json(handler, status, anthropic.error_body("overloaded_error", message))


# Relay: the first attempt, then a single retry on another target (nothing was written to the client).
RELAY_ATTEMPTS = 2
REPLICAS_DOWN = "no model available: the replicas are unreachable"


def _serve_local(handler: RequestHandler, engine: Engine, local: Callable[[RequestHandler], None]) -> None:
    """Serves locally a request whose `LOCAL` target has already been reserved (`claim`)."""
    ok = False
    try:
        local(handler)
        ok = _succeeded(handler.status_sent)
    finally:
        engine.dispatcher.end(dispatch.LOCAL, ok)


def _relay_to(handler: RequestHandler, engine: Engine, path: str, target: str) -> str:
    """Relays the request to replica `target` (already reserved). Returns the outcome of `dispatch.relay`."""
    peer = engine.replicas.get(target)
    if peer is None:  # replica removed from the registry between selection and relay: counts as unreachable
        engine.dispatcher.end(target, False)
        return "retry"
    status: dict[str, int | None] = {"code": None}

    def write_head(code: int, headers: list[tuple[str, str]]) -> None:
        status["code"] = code
        handler.send_response(code)
        for name, value in headers:
            handler.send_header(name, value)
        handler.end_headers()

    def write_chunk(block: bytes) -> None:
        handler.wfile.write(block)
        handler.wfile.flush()

    outcome, ok = "retry", False
    try:
        outcome = dispatch.relay(
            peer,
            engine.config.cluster_secret or "",
            path,
            handler.raw_body,
            handler.headers,
            write_head,
            write_chunk,
            engine.relay_timeout_s,
        )
        ok = outcome == "done" and _succeeded(status["code"])
    finally:
        engine.dispatcher.end(target, ok)
    if outcome != "done":
        handler.close_connection = True
    return outcome


def _inference(
    handler: RequestHandler,
    path: str,
    local: Callable[[RequestHandler], None],
    unavailable: Callable[[RequestHandler, str], None],
) -> None:
    """Public inference route. Master in replica mode: relay to the chosen target. Otherwise, local.

    `unavailable` writes the 503 in the route's format, when no target responds.
    """
    engine = handler.server.engine
    # Server stopped: 503 `server_stopped` via the local path, before any relay.
    if not engine.dispatching() or not engine.accepting:
        local(handler)
        return
    session = dispatch.session_of(handler.body, handler.headers)
    target = engine.dispatcher.claim(session)
    if target is None:
        local(handler)
        return
    tried: set[str] = set()
    while target is not None:
        if target == dispatch.LOCAL:
            _serve_local(handler, engine, local)
            return
        if _relay_to(handler, engine, path, target) != "retry":
            return
        tried.add(target)
        if len(tried) == RELAY_ATTEMPTS:
            break
        target = engine.dispatcher.claim(session, frozenset(tried))
    unavailable(handler, REPLICAS_DOWN)


def _chat_unavailable(handler: RequestHandler, message: str) -> None:
    send_error_json(handler, 503, "no_model_loaded", message)


def _messages_unavailable(handler: RequestHandler, message: str) -> None:
    send_json(handler, 503, anthropic.error_body("overloaded_error", message))


def _chat_completions(handler: RequestHandler) -> None:
    _inference(handler, "/v1/chat/completions", _chat_local, _chat_unavailable)


def _runner_request(engine: Engine, body: dict, model: str | None) -> dict:
    """`gen` command of the body. Raises `chat.BadRequest` if the body has an image the loaded model cannot
    read, or an image that is not a `data:` URI. Checked on the engine serving the request: a master
    that relays does not validate the body, the replica receiving it validates with its own model."""
    req = chat.build_runner_request(body, model)
    if chat.image_uris(req["messages"]) and not engine.vision:
        raise chat.BadRequest("this model does not read images")
    return req


def _chat_local(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if handler.body is None:
        send_error_json(handler, 400, "invalid_request_error", "JSON body required")
        return
    model = engine.think_model()
    try:
        req = _runner_request(engine, handler.body, model)
    except chat.BadRequest as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    splitter = reasoning.Splitter(model, *chat.thinking_params(handler.body, model))
    if chat.wants_stream(handler.body):
        _stream_chat(handler, engine, req, handler.body, splitter)
        return
    events = _open_events(handler, engine, req)
    if events is None:
        return
    try:
        payload = chat.build_response(req["id"], engine.model_id, events, int(time.time()), splitter)
    except chat.RunnerFailure as err:
        send_json(handler, err.status, err.body())
        return
    send_json(handler, 200, payload)


# Write errors that mean: the client is gone.
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _stream_sse(
    handler: RequestHandler,
    engine: Engine,
    req: dict,
    events: Iterator[dict],
    chunks: Iterator[Any],
    encode: Callable[[Any], bytes],
    end: bytes = b"",
) -> None:
    """SSE response: one frame per item of `chunks` (encode), then `end`. End = close."""
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()
        for item in chunks:
            handler.wfile.write(encode(item))
            handler.wfile.flush()
        if end:
            handler.wfile.write(end)
            handler.wfile.flush()
    except CLIENT_GONE:
        # The client is gone: cancel, then drain the event queue without writing anything.
        chunks.close()
        engine.cancel(req["id"])
        for _ in events:
            pass


def _stream_chat(
    handler: RequestHandler, engine: Engine, req: dict, body: dict, splitter: reasoning.Splitter
) -> None:
    """OpenAI SSE response: one frame per fragment, then [DONE]."""
    events = _open_events(handler, engine, req)
    if events is None:
        return
    chunks = chat.stream_chunks(
        req["id"], engine.model_id, events, int(time.time()), chat.wants_usage(body), splitter
    )
    _stream_sse(handler, engine, req, events, chunks, chat.sse, chat.SSE_DONE)


def _messages(handler: RequestHandler) -> None:
    """POST /v1/messages (Anthropic Messages): same path as /v1/chat/completions, Anthropic format."""
    _inference(handler, "/v1/messages", _messages_local, _messages_unavailable)


def _mirror_inference(handler: RequestHandler, local: Callable[[RequestHandler], None]) -> None:
    """Signed mirror route (`/cluster/v1/*`), replica only: same function as the public route."""
    if handler.server.engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "only a replica receives a relayed request")
        return
    local(handler)


def _cluster_chat_completions(handler: RequestHandler) -> None:
    _mirror_inference(handler, _chat_local)


def _cluster_messages(handler: RequestHandler) -> None:
    _mirror_inference(handler, _messages_local)


def _messages_local(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if handler.body is None:
        send_json(handler, 400, anthropic.error_body("invalid_request_error", "JSON body required"))
        return
    model = engine.think_model()
    try:
        body = anthropic.to_chat_body(handler.body)
        req = _runner_request(engine, body, model)
    except chat.BadRequest as err:
        send_json(handler, 400, anthropic.error_body("invalid_request_error", str(err)))
        return
    splitter = reasoning.Splitter(model, *chat.thinking_params(body, model))
    message_id = anthropic.message_id()
    events = _open_events(handler, engine, req, _anthropic_unavailable, _messages_decision_refused)
    if events is None:
        return
    if chat.wants_stream(body):
        chunks = anthropic.stream_events(message_id, engine.model_id, events, splitter)
        _stream_sse(handler, engine, req, events, chunks, lambda pair: anthropic.sse(*pair))
        return
    try:
        payload = anthropic.build_message(message_id, engine.model_id, events, splitter)
    except chat.RunnerFailure as err:
        send_json(handler, err.status, anthropic.failure_body(err))
        return
    send_json(handler, 200, payload)


# Maximum number of texts per embeddings request.
EMBED_INPUT_MAX = 256


def _embed_inputs(raw: Any) -> list[str] | None:
    """Texts of `input`: a non-empty string, or a non-empty list of strings (at most EMBED_INPUT_MAX)."""
    if isinstance(raw, str):
        return [raw] if raw else None
    if isinstance(raw, list) and raw and len(raw) <= EMBED_INPUT_MAX and all(isinstance(t, str) for t in raw):
        return raw
    return None


def _embed_base64(vector: list[float]) -> str:
    """Vector as little-endian float32, encoded in base64: `encoding_format: "base64"` of the OpenAI
    format."""
    return base64.b64encode(struct.pack(f"<{len(vector)}f", *vector)).decode("ascii")


def _embeddings(handler: RequestHandler) -> None:
    """POST /v1/embeddings (OpenAI format). Always served locally: never relayed to a replica."""
    engine = handler.server.engine
    if handler.body is None:
        send_error_json(handler, 400, "invalid_request_error", "JSON body required")
        return
    inputs = _embed_inputs(handler.body.get("input"))
    if inputs is None:
        send_error_json(
            handler,
            400,
            "invalid_request_error",
            f"input: a non-empty string, or a non-empty list of strings ({EMBED_INPUT_MAX} at most)",
        )
        return
    encoding = handler.body.get("encoding_format")
    if encoding not in (None, "float", "base64"):
        send_error_json(handler, 400, "invalid_request_error", 'encoding_format: "float" or "base64"')
        return
    try:
        done = engine.embed(inputs)
    except Stopped as err:
        send_error_json(handler, 503, "server_stopped", str(err))
        return
    except EmbeddingsNotLoaded as err:
        send_error_json(handler, 503, "no_model_loaded", str(err))
        return
    except RunnerError as err:
        send_error_json(handler, 500, "runner_error", str(err))
        return
    tokens = int(done.get("prompt_tokens") or 0)
    encode = _embed_base64 if encoding == "base64" else list
    data = [
        {"object": "embedding", "index": i, "embedding": encode(vector)}
        for i, vector in enumerate(done.get("embeddings") or [])
    ]
    send_json(
        handler,
        200,
        {
            "object": "list",
            "data": data,
            "model": done["model"],
            "usage": {"prompt_tokens": tokens, "total_tokens": tokens},
        },
    )


def _admin_pairing_code(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if engine.config.role != "master":
        send_error_json(handler, 409, "not_master", "only a master opens a pairing code")
        return
    code = engine.pairing.new_code()
    send_json(handler, 200, {"code": code, "expires_at": engine.pairing.expires_at})


def _admin_cluster_join(handler: RequestHandler) -> None:
    body = handler.body or {}
    master, code = body.get("master"), body.get("code")
    if not isinstance(master, str) or not isinstance(code, str):
        send_error_json(handler, 400, "invalid_request_error", "master and code: strings required")
        return
    engine = handler.server.engine
    try:
        engine.join_cluster(master, code)
    except ValueError as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    except JoinFailed as err:
        send_error_json(handler, 502, "join_failed", str(err))
        return
    send_json(handler, 200, {"joined": True, "cluster": discovery.cluster_tag(engine.config.cluster_secret)})


def _admin_cluster_leave(handler: RequestHandler) -> None:
    handler.server.engine.set_cluster_secret(None)
    send_json(handler, 200, {"joined": False})


def _cluster_join_start(handler: RequestHandler) -> None:
    """Open: no signature (the secret does not exist yet). The code is never sent."""
    public = (handler.body or {}).get("public")
    if not isinstance(public, str):
        send_error_json(handler, 400, "invalid_request_error", "public: DH public key required")
        return
    try:
        client_public = parse_public(public)
    except ValueError as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    try:
        session_id, server_public = handler.server.engine.start_join(client_public)
    except PairingClosed as err:
        send_error_json(handler, 403, "pairing_closed", str(err))
        return
    send_json(handler, 200, {"session": session_id, "public": hex(server_public)})


def _cluster_join_finish(handler: RequestHandler) -> None:
    """Open: returns the master's proof and the sealed secret if the replica's proof is correct."""
    body = handler.body or {}
    session_id, client_proof = body.get("session"), body.get("proof")
    if not isinstance(session_id, str) or not isinstance(client_proof, str):
        send_error_json(handler, 400, "invalid_request_error", "session and proof: strings required")
        return
    try:
        result = handler.server.engine.finish_join(session_id, client_proof)
    except BadSession as err:
        send_error_json(handler, 403, "bad_session", str(err))
        return
    except BadCode as err:
        send_error_json(handler, 403, "bad_code", str(err))
        return
    except PairingClosed as err:
        send_error_json(handler, 403, "pairing_closed", str(err))
        return
    send_json(handler, 200, result)


def _cluster_ping(handler: RequestHandler) -> None:
    """Minimal signed route: used by tests and the following issues."""
    send_json(handler, 200, {"name": handler.server.engine.node_name, "version": VERSION})


def _cluster_state(handler: RequestHandler) -> None:
    """Signed state served to the cluster master. Never an API key or a secret."""
    send_json(handler, 200, handler.server.engine.cluster_state())


# Block size read then sent for a model file.
MODEL_BLOCK = 1024 * 1024


def _cluster_model_folder(handler: RequestHandler, model_id: str) -> Path | None:
    """Folder of model `model_id`, looked up in the local list. Missing: 404 and None."""
    for item in models.scan(handler.server.engine.config.models_dir):
        if item["id"] == model_id:
            return Path(item["path"])
    send_error_json(handler, 404, "unknown_model", f"unknown model: {model_id}")
    return None


def _cluster_model_manifest(handler: RequestHandler) -> None:
    """Signed manifest of a local model: paths, sizes and sha256 of each file."""
    model_id = handler.query.get("id")
    if not model_id:
        send_error_json(handler, 400, "invalid_request_error", "id: model identifier required")
        return
    folder = _cluster_model_folder(handler, model_id)
    if folder is None:
        return
    try:
        manifest = sync_master.manifest(model_id, folder)
    except OSError as err:
        send_error_json(handler, 500, "io_error", str(err))
        return
    send_json(handler, 200, manifest)


def _cluster_model_file(handler: RequestHandler) -> None:
    """A file listed in the manifest of a local model, in blocks, with range `bytes=N-`."""
    model_id = handler.query.get("id")
    if not model_id:
        send_error_json(handler, 400, "invalid_request_error", "id: model identifier required")
        return
    folder = _cluster_model_folder(handler, model_id)
    if folder is None:
        return
    path = sync_master.safe_file(folder, handler.query.get("path") or "")
    if path is None:
        send_error_json(handler, 400, "bad_path", "path: manifest file, relative to the model")
        return
    try:
        stream = path.open("rb")
    except OSError:
        send_error_json(handler, 404, "not_found", "file missing from model")
        return
    with stream:
        _send_model_file(handler, stream)


def _send_model_file(handler: RequestHandler, stream: Any) -> None:
    size = os.fstat(stream.fileno()).st_size
    span = sync_master.parse_range(handler.headers.get("Range"), size)
    if span == "invalid":
        body = {"error": {"type": "invalid_range", "message": "Range: bytes=N- expected, with N < size"}}
        send_json(handler, 416, body, {"Content-Range": f"bytes */{size}"})
        return
    if span is None:
        start, length, status, extra = 0, size, 200, {}
    else:
        start, end = span
        length, status = end - start + 1, 206
        extra = {"Content-Range": f"bytes {start}-{end}/{size}"}
    try:
        handler.send_response(status)
        handler.send_header("Content-Type", "application/octet-stream")
        handler.send_header("Content-Length", str(length))
        handler.send_header("Accept-Ranges", "bytes")
        for name, value in extra.items():
            handler.send_header(name, value)
        handler.end_headers()
        stream.seek(start)
        remaining = length
        while remaining > 0:
            block = stream.read(min(MODEL_BLOCK, remaining))
            if not block:
                break
            handler.wfile.write(block)
            remaining -= len(block)
    except CLIENT_GONE:
        # The client left mid-send: stop silently.
        return


def _cluster_sync_start(handler: RequestHandler) -> None:
    """Replica, signed route: the calling master requests a model. Its address comes from the connection."""
    engine = handler.server.engine
    if engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "only a replica receives a model")
        return
    body = handler.body or {}
    model_id, port = body.get("id"), body.get("port")
    if not sync_replica.valid_model_id(model_id):
        send_error_json(handler, 400, "invalid_request_error", "id: valid model identifier required")
        return
    if type(port) is not int or not 1 <= port <= 65535:
        send_error_json(handler, 400, "invalid_request_error", "port: integer between 1 and 65535")
        return
    # The master's host is the signed caller, never an address from the body.
    ip = handler.client_address[0]
    master = f"[{ip}]:{port}" if ":" in ip else f"{ip}:{port}"
    try:
        state = engine.puller.pull(master, model_id)
    except DownloadBusy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    except sync_replica.SyncError as err:
        send_error_json(handler, 502, "sync_failed", str(err))
        return
    send_json(handler, 202, state)


def _cluster_sync_state(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.puller.state())


def _admin_replicas(handler: RequestHandler) -> None:
    """Cluster replicas seen by this Mac. Empty list if this Mac is not master."""
    engine = handler.server.engine
    replicas = engine.replicas.list() if engine.config.role == "master" else []
    send_json(handler, 200, {"replicas": replicas})


def _admin_mode(handler: RequestHandler) -> None:
    mode = (handler.body or {}).get("mode")
    if mode not in MODES:
        send_error_json(handler, 400, "invalid_request_error", f"mode: {', '.join(MODES)} expected")
        return
    try:
        handler.server.engine.set_mode(mode)
    except ValueError as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    send_json(handler, 200, {"mode": mode})


def _admin_role(handler: RequestHandler) -> None:
    role = (handler.body or {}).get("role")
    if role not in ROLES:
        send_error_json(handler, 400, "invalid_request_error", f"role: {' or '.join(ROLES)} expected")
        return
    try:
        handler.server.engine.set_role(role)
    except ValueError as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    send_json(handler, 200, {"role": role})


# Open /cluster/* routes (pairing): no signature. Every other /cluster/* route is signed.
CLUSTER_OPEN_PATHS = ("/cluster/join/start", "/cluster/join/finish")
# Body of a /cluster/* request: cap, beyond which 413.
CLUSTER_BODY_MAX = 1024 * 1024
# Body of inference mirror routes (`/cluster/v1/*`): a chat request can be heavy.
CLUSTER_INFER_BODY_MAX = 32 * 1024 * 1024
# Beyond the cap, the announced body is drained up to this size before closing.
DRAIN_MAX = 8 * CLUSTER_BODY_MAX
# Body of decision routes (`/v1/systemone`, `/v1/evaluate`): relayed byte for byte, 413 beyond.
DECISION_BODY_MAX = 32 * 1024 * 1024
# Draining of a refused body: twice the cap, so the 413 arrives without an abrupt close.
DECISION_DRAIN_MAX = 2 * DECISION_BODY_MAX
DECISION_PATHS = ("/v1/systemone", "/v1/evaluate")

ROUTES: dict[tuple[str, str], Callable[[RequestHandler], None]] = {
    ("GET", "/health"): _health,
    ("GET", "/v1/models"): _models,
    ("GET", "/v1/status"): _status,
    ("GET", "/admin/state"): _admin_state,
    ("GET", "/admin/activity"): _admin_activity,
    ("GET", "/admin/peers"): _admin_peers,
    ("GET", "/admin/models/local"): _admin_models_local,
    ("GET", "/admin/config"): _admin_config_get,
    ("GET", "/admin/api-key"): _admin_api_key_get,
    ("POST", "/admin/api-key"): _admin_api_key_new,
    ("POST", "/admin/config"): _admin_config_set,
    ("POST", "/admin/load"): _admin_load,
    ("GET", "/admin/downloads"): _admin_downloads,
    ("POST", "/admin/unload"): _admin_unload,
    ("POST", "/admin/cancel"): _admin_cancel,
    ("POST", "/admin/stop"): _admin_stop,
    ("POST", "/admin/start"): _admin_start,
    ("POST", "/admin/cluster/pairing-code"): _admin_pairing_code,
    ("POST", "/admin/cluster/join"): _admin_cluster_join,
    ("POST", "/admin/cluster/leave"): _admin_cluster_leave,
    ("GET", "/admin/replicas"): _admin_replicas,
    ("POST", "/admin/role"): _admin_role,
    ("POST", "/admin/mode"): _admin_mode,
    ("POST", "/cluster/join/start"): _cluster_join_start,
    ("POST", "/cluster/join/finish"): _cluster_join_finish,
    ("GET", "/cluster/ping"): _cluster_ping,
    ("GET", "/cluster/state"): _cluster_state,
    ("GET", "/cluster/model/manifest"): _cluster_model_manifest,
    ("GET", "/cluster/model/file"): _cluster_model_file,
    ("POST", "/cluster/sync"): _cluster_sync_start,
    ("GET", "/cluster/sync"): _cluster_sync_state,
    ("POST", "/cluster/load"): _cluster_load,
    ("POST", "/cluster/unload"): _cluster_unload,
    ("POST", "/v1/chat/completions"): _chat_completions,
    ("POST", "/v1/messages"): _messages,
    ("POST", "/v1/systemone"): _systemone,
    ("POST", "/v1/evaluate"): _evaluate,
    ("POST", "/v1/embeddings"): _embeddings,
    ("POST", "/cluster/v1/chat/completions"): _cluster_chat_completions,
    ("POST", "/cluster/v1/messages"): _cluster_messages,
}


class _Server(ThreadingHTTPServer):
    """Server with one thread per connection. The accept loop only accepts: each connection's
    thread is started by `_launch`, in its own thread. Starting a thread hands control back to the
    launching thread; done in the accept loop, this lets the system queue overflow under a burst (it
    is capped by `kern.ipc.somaxconn`, 128 by default on macOS) and connections get dropped."""

    engine: Engine
    # Connection queue size requested from the system (library default: 5).
    request_queue_size = 512

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Accepted connections, waiting for their thread. `None` stops `_launch`.
        self._accepted: queue.SimpleQueue[tuple[Any, Any] | None] = queue.SimpleQueue()
        self._launcher = threading.Thread(target=self._launch, name="one-launch", daemon=True)
        self._launcher.start()

    def process_request(self, request: Any, client_address: Any) -> None:
        self._accepted.put((request, client_address))

    def _launch(self) -> None:
        while True:
            item = self._accepted.get()
            if item is None:
                return
            super().process_request(*item)

    def server_close(self) -> None:
        self._accepted.put(None)
        super().server_close()


class RequestHandler(BaseHTTPRequestHandler):
    body: dict[str, Any] | None = None  # JSON body of a POST; None if empty or another method
    query: dict[str, str] = {}  # first value of each query string parameter
    raw_body: bytes = b""  # raw body, read only once (signature of /cluster/* routes)
    _raw_read: bool = False
    status_sent: int | None = None  # status of the response sent for this request

    def log_message(self, format: str, *args: Any) -> None:
        """No per-request trace on stderr."""

    def send_response(self, code: int, message: str | None = None) -> None:
        self.status_sent = code
        super().send_response(code, message)

    def do_GET(self) -> None:
        self._handle("GET")

    def do_POST(self) -> None:
        self._handle("POST")

    def do_PUT(self) -> None:
        self._handle("PUT")

    def do_DELETE(self) -> None:
        self._handle("DELETE")

    def _handle(self, method: str) -> None:
        self.body = None
        self.raw_body = b""
        self._raw_read = False
        self.status_sent = None
        parts = urlsplit(self.path)
        path = parts.path
        if path.startswith("/admin/") and not _is_loopback(self.client_address[0]):
            send_error_json(self, 403, "forbidden", "local calls only")
            return
        # /cluster/*: raw body capped, then signature (except pairing, which is open).
        if path.startswith("/cluster/"):
            limit = CLUSTER_INFER_BODY_MAX if path.startswith("/cluster/v1/") else CLUSTER_BODY_MAX
            if not self._read_raw(limit):
                return
            if path not in CLUSTER_OPEN_PATHS and not self._cluster_signed(method):
                return
        # Access control before reading the body and before routing.
        api_key = self.server.engine.config.api_key
        if api_key and path.startswith("/v1/") and not _key_matches(self, api_key):
            _send_unauthorized(self, path)
            return
        # Decision routes: raw body capped at 8 MiB (413), relayed as-is by the route.
        if method == "POST" and path in DECISION_PATHS:
            if not self._read_raw(DECISION_BODY_MAX, DECISION_DRAIN_MAX):
                return
        if method == "POST" and not self._read_body():
            return
        self.query = {key: values[0] for key, values in parse_qs(parts.query).items()}
        route = ROUTES.get((method, path))
        if route is None:
            send_error_json(self, 404, "not_found", f"unknown route: {method} {path}")
            return
        route(self)

    def _cluster_signed(self, method: str) -> bool:
        """True if the request is signed with the cluster secret. Otherwise 401 already sent."""
        ok = verify(
            self.server.engine.config.cluster_secret,
            method,
            self.path,
            self.raw_body,
            self.headers.get("X-One-Timestamp"),
            self.headers.get("X-One-Signature"),
            time.time(),
        )
        if not ok:
            message = "missing or invalid signature, or timestamp outside window"
            send_error_json(self, 401, "bad_signature", message)
        return ok

    def _read_raw(self, limit: int | None, drain_max: int = DRAIN_MAX) -> bool:
        """Reads the raw body, only once. False if refused (400 or 413 already sent).

        Beyond `limit`, the announced body is drained up to `drain_max` bytes, then the connection closes.
        """
        if self._raw_read:
            return True
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            send_error_json(self, 400, "invalid_request_error", "Invalid Content-Length")
            return False
        if limit is not None and length > limit:
            send_error_json(self, 413, "payload_too_large", f"body limited to {limit} bytes")
            # Announced body drained (bounded) before closing: otherwise closing resets the connection.
            self.close_connection = True
            if length <= drain_max:
                self.rfile.read(length)
            return False
        self.raw_body = self.rfile.read(length) if length else b""
        self._raw_read = True
        return True

    def _read_body(self) -> bool:
        """Decode a POST body into a JSON object. False if invalid (400 already sent)."""
        if not self._read_raw(None):
            return False
        if not self.raw_body:
            return True
        try:
            body = json.loads(self.raw_body.decode("utf-8"))
        except ValueError:
            send_error_json(self, 400, "invalid_request_error", "invalid JSON body")
            return False
        if not isinstance(body, dict):
            send_error_json(self, 400, "invalid_request_error", "the body must be a JSON object")
            return False
        self.body = body
        return True


def make_server(engine: Engine, host: str, port: int) -> _Server:
    """Build the server without starting it. `port=0`: free port, read from `server_address[1]`."""
    server = _Server((host, port), RequestHandler)
    server.engine = engine
    # Actual listening address: `/admin/state` compares the configuration against these values.
    engine.bound(host, server.server_address[1])
    return server


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="python -m one.server", description="Odyssai-one HTTP server.")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    args = parser.parse_args(argv)
    engine = Engine(cfg, config_path=default_path())
    engine.startup()
    server = make_server(engine, args.host, args.port)
    # After `make_server`: the listening port is known. No effect outside `replica` mode.
    engine.start_discovery()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
