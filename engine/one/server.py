"""Routage HTTP et serialisation JSON. Aucun etat ici : il vit dans `Engine`.

Ajouter une route = une ligne dans `ROUTES`, plus la fonction qui l'implemente.
Les routes `/admin/*` ne repondent qu'aux appels de bouclage (voir `_is_loopback`).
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


# Alias gardé sous ce nom : `_handle` et les tests passent par lui.
_is_loopback = is_loopback


def _presented_keys(handler: RequestHandler) -> list[str]:
    """Cles presentees par le client : `Authorization: Bearer <cle>` et/ou `x-api-key: <cle>`."""
    keys = []
    scheme, _, token = (handler.headers.get("Authorization") or "").partition(" ")
    if scheme.lower() == "bearer" and token.strip():
        keys.append(token.strip())
    x_key = handler.headers.get("x-api-key")
    if x_key and x_key.strip():
        keys.append(x_key.strip())
    return keys


def _key_matches(handler: RequestHandler, expected: str) -> bool:
    """Comparaison en temps constant, sur des octets. Jamais `==`."""
    want = expected.encode("utf-8")
    return any(hmac.compare_digest(got.encode("utf-8"), want) for got in _presented_keys(handler))


def _send_unauthorized(handler: RequestHandler, path: str) -> None:
    """401 au format de la famille de la route : Anthropic pour /v1/messages, OpenAI sinon."""
    message = "clé d'API absente ou invalide"
    headers = {"WWW-Authenticate": "Bearer"}
    if path == "/v1/messages":
        send_json(handler, 401, anthropic.error_body("authentication_error", message), headers)
    else:
        send_json(handler, 401, {"error": {"message": message, "type": "invalid_api_key"}}, headers)


def _health(handler: RequestHandler) -> None:
    send_json(handler, 200, {"status": "ok", "version": VERSION, "build": sysinfo.build()})


def _status(handler: RequestHandler) -> None:
    """Etat du noeud pour un tableau de bord distant : derriere la cle d'API comme tout `/v1/*`."""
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
    """La cle d'API en clair, pour que l'app la montre a l'utilisateur. Boucle locale seulement."""
    send_json(handler, 200, {"api_key": handler.server.engine.config.api_key})


def _admin_api_key_new(handler: RequestHandler) -> None:
    """Tire une nouvelle cle d'API, la sauve et la rend. L'ancienne cesse de marcher aussitot."""
    key = secrets.token_urlsafe(32)
    handler.server.engine.update_config(api_key=key)
    send_json(handler, 200, {"api_key": key})


# Seuls reglages modifiables par POST /admin/config.
CONFIG_KEYS = ("autoload", "publish", "api_key", "models_dir", "batch")


def _admin_config_set(handler: RequestHandler) -> None:
    body = handler.body or {}
    for key in body:
        if key not in CONFIG_KEYS:
            message = f"reglage inconnu ou non modifiable : {key}"
            send_error_json(handler, 400, "invalid_request_error", message)
            return
    # Validation complete dans Engine.update_config : une valeur refusee ne change rien.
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
        send_error_json(handler, 400, "invalid_request_error", "model : id ou chemin d'un dossier requis")
        return
    force = body.get("force", False)
    if not isinstance(force, bool):
        send_error_json(handler, 400, "invalid_request_error", "force : un booleen attendu")
        return
    allow_code = body.get("allow_code", False)
    if not isinstance(allow_code, bool):
        send_error_json(handler, 400, "invalid_request_error", "allow_code : un booleen attendu")
        return
    _start_load(handler, model, force, allow_code)


def _start_load(
    handler: RequestHandler, model: str, force: bool, allow_code: bool, batch: bool | None = None
) -> None:
    """Lance un chargement : 202 si accepte, codes d'erreur communs a `/admin/load` et `/cluster/load`.

    `batch` None : le reglage `config.batch` du serveur ; un booleen l'impose pour ce chargement.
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
        send_error_json(handler, 400, "invalid_request_error", "kind : chat ou embeddings attendu")
        return
    try:
        handler.server.engine.unload(kind)
    except Busy as err:
        send_error_json(handler, 409, "busy", str(err))
        return
    send_json(handler, 200, {"status": "absent"})


def _cluster_load(handler: RequestHandler) -> None:
    """Replica, route signee : charge un modele de sa liste locale (celui qu'il vient de recevoir).

    Comme `/admin/load`, sans `force` ni `allow_code` : un modele recu du master est deja de confiance.
    """
    engine = handler.server.engine
    if engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "seul un replica charge un modèle reçu du master")
        return
    body = handler.body or {}
    model_id = body.get("id")
    local_ids = {item["id"] for item in models.scan(engine.config.models_dir)}
    if not isinstance(model_id, str) or model_id not in local_ids:
        send_error_json(handler, 400, "invalid_request_error", "id : modèle de la liste locale requis")
        return
    # Mode lot voulu par le master ; absent : faux, le reglage du replica ne s'applique pas.
    batch = body.get("batch", False)
    if not isinstance(batch, bool):
        send_error_json(handler, 400, "invalid_request_error", "batch : un booléen attendu")
        return
    _start_load(handler, model_id, False, False, batch)


def _cluster_unload(handler: RequestHandler) -> None:
    """Replica, route signee : decharge le modele, comme `/admin/unload`."""
    engine = handler.server.engine
    if engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "seul un replica décharge un modèle reçu du master")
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
        send_error_json(handler, 400, "invalid_request_error", "since : un entier attendu")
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
    """Ouvre la generation. Envoie la 503 (au format `fail`) et rend None si elle ne peut pas demarrer.

    Un modele de decision charge n'est pas de generation : `refuse` ecrit la 400, au format de la route.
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
    """Relais d'une route de decision : la reponse du serveur de decision, telle quelle, ou une erreur."""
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
    """503 d'un arret ou d'un manque de modele, au format Anthropic : `overloaded_error` dans les deux cas."""
    send_json(handler, status, anthropic.error_body("overloaded_error", message))


# Relais : la premiere tentative, puis une seule reprise sur une autre cible (rien n'a ete ecrit au client).
RELAY_ATTEMPTS = 2
REPLICAS_DOWN = "aucun modèle disponible : les replicas sont injoignables"


def _serve_local(handler: RequestHandler, engine: Engine, local: Callable[[RequestHandler], None]) -> None:
    """Sert en local une requete dont la cible `LOCAL` a deja ete reservee (`claim`)."""
    ok = False
    try:
        local(handler)
        ok = _succeeded(handler.status_sent)
    finally:
        engine.dispatcher.end(dispatch.LOCAL, ok)


def _relay_to(handler: RequestHandler, engine: Engine, path: str, target: str) -> str:
    """Relaie la requete vers le replica `target` (deja reserve). Rend l'issue de `dispatch.relay`."""
    peer = engine.replicas.get(target)
    if peer is None:  # replica retire du registre entre le choix et le relais : compte comme injoignable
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
    """Route d'inference publique. Master en mode replica : relais vers la cible choisie. Sinon, local.

    `unavailable` ecrit le 503 au format de la route, quand aucune cible ne repond.
    """
    engine = handler.server.engine
    # Serveur arrete : 503 `server_stopped` par le chemin local, avant tout relais.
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
    """Commande `gen` du corps. Leve `chat.BadRequest` si le corps porte une image que le modele charge ne lit
    pas, ou une image qui n'est pas une URI `data:`. Controle sur le moteur qui sert la requete : un master
    qui relaie ne valide pas le corps, le replica qui le reçoit valide avec son propre modele."""
    req = chat.build_runner_request(body, model)
    if chat.image_uris(req["messages"]) and not engine.vision:
        raise chat.BadRequest("ce modèle ne lit pas les images")
    return req


def _chat_local(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if handler.body is None:
        send_error_json(handler, 400, "invalid_request_error", "corps JSON requis")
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
        send_error_json(handler, 500, "runner_error", str(err))
        return
    send_json(handler, 200, payload)


# Erreurs d'ecriture qui signifient : le client est parti.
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
    """Reponse SSE : une trame par element de `chunks` (encode), puis `end`. Fin = fermeture."""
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
        # Le client est parti : on annule, puis on vide la file d'evenements sans rien ecrire.
        chunks.close()
        engine.cancel(req["id"])
        for _ in events:
            pass


def _stream_chat(
    handler: RequestHandler, engine: Engine, req: dict, body: dict, splitter: reasoning.Splitter
) -> None:
    """Reponse SSE OpenAI : une trame par fragment, puis [DONE]."""
    events = _open_events(handler, engine, req)
    if events is None:
        return
    chunks = chat.stream_chunks(
        req["id"], engine.model_id, events, int(time.time()), chat.wants_usage(body), splitter
    )
    _stream_sse(handler, engine, req, events, chunks, chat.sse, chat.SSE_DONE)


def _messages(handler: RequestHandler) -> None:
    """POST /v1/messages (Anthropic Messages) : meme chemin que /v1/chat/completions, format Anthropic."""
    _inference(handler, "/v1/messages", _messages_local, _messages_unavailable)


def _mirror_inference(handler: RequestHandler, local: Callable[[RequestHandler], None]) -> None:
    """Route miroir signee (`/cluster/v1/*`), replica seulement : meme fonction que la route publique."""
    if handler.server.engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "seul un replica reçoit une requête relayée")
        return
    local(handler)


def _cluster_chat_completions(handler: RequestHandler) -> None:
    _mirror_inference(handler, _chat_local)


def _cluster_messages(handler: RequestHandler) -> None:
    _mirror_inference(handler, _messages_local)


def _messages_local(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if handler.body is None:
        send_json(handler, 400, anthropic.error_body("invalid_request_error", "corps JSON requis"))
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
        send_json(handler, 500, anthropic.error_body("api_error", str(err)))
        return
    send_json(handler, 200, payload)


# Nombre maximal de textes par requete d'embeddings.
EMBED_INPUT_MAX = 256


def _embed_inputs(raw: Any) -> list[str] | None:
    """Textes de `input` : une chaine non vide, ou une liste non vide de chaines (au plus EMBED_INPUT_MAX)."""
    if isinstance(raw, str):
        return [raw] if raw else None
    if isinstance(raw, list) and raw and len(raw) <= EMBED_INPUT_MAX and all(isinstance(t, str) for t in raw):
        return raw
    return None


def _embed_base64(vecteur: list[float]) -> str:
    """Vecteur en float32 little-endian, encode en base64 : `encoding_format: "base64"` du format OpenAI."""
    return base64.b64encode(struct.pack(f"<{len(vecteur)}f", *vecteur)).decode("ascii")


def _embeddings(handler: RequestHandler) -> None:
    """POST /v1/embeddings (format OpenAI). Toujours servi localement : jamais relaye vers un replica."""
    engine = handler.server.engine
    if handler.body is None:
        send_error_json(handler, 400, "invalid_request_error", "corps JSON requis")
        return
    inputs = _embed_inputs(handler.body.get("input"))
    if inputs is None:
        send_error_json(
            handler,
            400,
            "invalid_request_error",
            f"input : une chaîne non vide, ou une liste non vide de chaînes ({EMBED_INPUT_MAX} au plus)",
        )
        return
    encoding = handler.body.get("encoding_format")
    if encoding not in (None, "float", "base64"):
        send_error_json(handler, 400, "invalid_request_error", 'encoding_format : "float" ou "base64"')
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
        {"object": "embedding", "index": i, "embedding": encode(vecteur)}
        for i, vecteur in enumerate(done.get("embeddings") or [])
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
        send_error_json(handler, 409, "not_master", "seul un master ouvre un code d'appairage")
        return
    code = engine.pairing.new_code()
    send_json(handler, 200, {"code": code, "expires_at": engine.pairing.expires_at})


def _admin_cluster_join(handler: RequestHandler) -> None:
    body = handler.body or {}
    master, code = body.get("master"), body.get("code")
    if not isinstance(master, str) or not isinstance(code, str):
        send_error_json(handler, 400, "invalid_request_error", "master et code : chaînes requises")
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
    """Ouverte : aucune signature (le secret n'existe pas encore). Le code n'est jamais envoye."""
    public = (handler.body or {}).get("public")
    if not isinstance(public, str):
        send_error_json(handler, 400, "invalid_request_error", "public : clé publique DH requise")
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
    """Ouverte : rend la preuve du master et le secret scelle si la preuve du replica est juste."""
    body = handler.body or {}
    session_id, client_proof = body.get("session"), body.get("proof")
    if not isinstance(session_id, str) or not isinstance(client_proof, str):
        send_error_json(handler, 400, "invalid_request_error", "session et proof : chaînes requises")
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
    """Route signee minimale : sert aux tests et aux issues suivantes."""
    send_json(handler, 200, {"name": handler.server.engine.node_name, "version": VERSION})


def _cluster_state(handler: RequestHandler) -> None:
    """Etat signe servi au master de la grappe. Jamais de clé d'API ni de secret."""
    send_json(handler, 200, handler.server.engine.cluster_state())


# Taille des blocs lus puis envoyes pour un fichier de modele.
MODEL_BLOCK = 1024 * 1024


def _cluster_model_folder(handler: RequestHandler, model_id: str) -> Path | None:
    """Dossier du modele `model_id`, cherche dans la liste locale. Absent : 404 et None."""
    for item in models.scan(handler.server.engine.config.models_dir):
        if item["id"] == model_id:
            return Path(item["path"])
    send_error_json(handler, 404, "unknown_model", f"modèle inconnu : {model_id}")
    return None


def _cluster_model_manifest(handler: RequestHandler) -> None:
    """Manifeste signe d'un modele local : chemins, tailles et sha256 de chaque fichier."""
    model_id = handler.query.get("id")
    if not model_id:
        send_error_json(handler, 400, "invalid_request_error", "id : identifiant du modèle requis")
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
    """Un fichier listé dans le manifeste d'un modele local, par blocs, avec plage `bytes=N-`."""
    model_id = handler.query.get("id")
    if not model_id:
        send_error_json(handler, 400, "invalid_request_error", "id : identifiant du modèle requis")
        return
    folder = _cluster_model_folder(handler, model_id)
    if folder is None:
        return
    path = sync_master.safe_file(folder, handler.query.get("path") or "")
    if path is None:
        send_error_json(handler, 400, "bad_path", "path : fichier du manifeste, relatif au modèle")
        return
    try:
        stream = path.open("rb")
    except OSError:
        send_error_json(handler, 404, "not_found", "fichier absent du modèle")
        return
    with stream:
        _send_model_file(handler, stream)


def _send_model_file(handler: RequestHandler, stream: Any) -> None:
    size = os.fstat(stream.fileno()).st_size
    span = sync_master.parse_range(handler.headers.get("Range"), size)
    if span == "invalid":
        body = {"error": {"type": "invalid_range", "message": "Range : bytes=N- attendu, avec N < taille"}}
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
        # Le client est parti en cours d'envoi : arret silencieux.
        return


def _cluster_sync_start(handler: RequestHandler) -> None:
    """Replica, route signee : le master appelant demande un modele. Son adresse vient de la connexion."""
    engine = handler.server.engine
    if engine.config.role != "replica":
        send_error_json(handler, 409, "not_replica", "seul un replica reçoit un modèle")
        return
    body = handler.body or {}
    model_id, port = body.get("id"), body.get("port")
    if not sync_replica.valid_model_id(model_id):
        send_error_json(handler, 400, "invalid_request_error", "id : identifiant de modèle valide requis")
        return
    if type(port) is not int or not 1 <= port <= 65535:
        send_error_json(handler, 400, "invalid_request_error", "port : entier entre 1 et 65535")
        return
    # L'hote du master est l'appelant signe, jamais une adresse du corps.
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
    """Replicas de la grappe vus par ce Mac. Liste vide si ce Mac n'est pas master."""
    engine = handler.server.engine
    replicas = engine.replicas.list() if engine.config.role == "master" else []
    send_json(handler, 200, {"replicas": replicas})


def _admin_mode(handler: RequestHandler) -> None:
    mode = (handler.body or {}).get("mode")
    if mode not in MODES:
        send_error_json(handler, 400, "invalid_request_error", f"mode : {', '.join(MODES)} attendu")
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
        send_error_json(handler, 400, "invalid_request_error", f"role : {' ou '.join(ROLES)} attendu")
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


# Routes /cluster/* ouvertes (appairage) : pas de signature. Toute autre route /cluster/* est signee.
CLUSTER_OPEN_PATHS = ("/cluster/join/start", "/cluster/join/finish")
# Corps d'une requete /cluster/* : plafond, au-dela duquel 413.
CLUSTER_BODY_MAX = 1024 * 1024
# Corps des routes miroir d'inference (`/cluster/v1/*`) : une requete de chat peut peser lourd.
CLUSTER_INFER_BODY_MAX = 32 * 1024 * 1024
# Au-dela du plafond, le corps annonce est vide jusqu'a cette taille avant fermeture.
DRAIN_MAX = 8 * CLUSTER_BODY_MAX
# Corps des routes de decision (`/v1/systemone`, `/v1/evaluate`) : relayes octet pour octet, 413 au-dela.
DECISION_BODY_MAX = 8 * 1024 * 1024
# Vidange du corps refuse : le double du plafond, pour que le 413 arrive sans fermeture brutale.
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
    """Serveur a un thread par connexion. La boucle d'ecoute ne fait qu'accepter : le thread de chaque
    connexion est lance par `_launch`, dans son propre thread. Lancer un thread rend la main au thread
    lance ; fait dans la boucle d'ecoute, cela laisse la file du systeme deborder sous une rafale (elle
    est plafonnee par `kern.ipc.somaxconn`, 128 par defaut sur macOS) et des connexions sont coupees."""

    engine: Engine
    # File d'attente de connexions demandee au systeme (defaut de la bibliotheque : 5).
    request_queue_size = 512

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # Connexions acceptees, en attente de leur thread. `None` arrete `_launch`.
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
    body: dict[str, Any] | None = None  # corps JSON d'un POST ; None si vide ou autre methode
    query: dict[str, str] = {}  # premiere valeur de chaque parametre de la chaine de requete
    raw_body: bytes = b""  # corps brut, lu une seule fois (signature des routes /cluster/*)
    _raw_read: bool = False
    status_sent: int | None = None  # statut de la reponse envoyee pour cette requete

    def log_message(self, format: str, *args: Any) -> None:
        """Pas de trace par requete sur stderr."""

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
            send_error_json(self, 403, "forbidden", "reserve aux appels locaux")
            return
        # /cluster/* : corps brut plafonne, puis signature (sauf l'appairage, ouvert).
        if path.startswith("/cluster/"):
            limit = CLUSTER_INFER_BODY_MAX if path.startswith("/cluster/v1/") else CLUSTER_BODY_MAX
            if not self._read_raw(limit):
                return
            if path not in CLUSTER_OPEN_PATHS and not self._cluster_signed(method):
                return
        # Controle d'acces avant la lecture du corps et avant le routage.
        api_key = self.server.engine.config.api_key
        if api_key and path.startswith("/v1/") and not _key_matches(self, api_key):
            _send_unauthorized(self, path)
            return
        # Routes de decision : corps brut plafonne a 8 Mio (413), relaye tel quel par la route.
        if method == "POST" and path in DECISION_PATHS:
            if not self._read_raw(DECISION_BODY_MAX, DECISION_DRAIN_MAX):
                return
        if method == "POST" and not self._read_body():
            return
        self.query = {key: values[0] for key, values in parse_qs(parts.query).items()}
        route = ROUTES.get((method, path))
        if route is None:
            send_error_json(self, 404, "not_found", f"route inconnue : {method} {path}")
            return
        route(self)

    def _cluster_signed(self, method: str) -> bool:
        """Vrai si la requete est signee avec le secret de grappe. Sinon 401 deja envoye."""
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
            message = "signature absente, invalide ou horodatage hors fenêtre"
            send_error_json(self, 401, "bad_signature", message)
        return ok

    def _read_raw(self, limit: int | None, drain_max: int = DRAIN_MAX) -> bool:
        """Lit le corps brut, une seule fois. Faux si refuse (400 ou 413 deja envoye).

        Au-dela de `limit`, le corps annonce est vide jusqu'a `drain_max` octets, puis la connexion ferme.
        """
        if self._raw_read:
            return True
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            send_error_json(self, 400, "invalid_request_error", "Content-Length invalide")
            return False
        if limit is not None and length > limit:
            send_error_json(self, 413, "payload_too_large", f"corps limité à {limit} octets")
            # Corps annoncé vidé (borné) avant fermeture : sinon la fermeture réinitialise la connexion.
            self.close_connection = True
            if length <= drain_max:
                self.rfile.read(length)
            return False
        self.raw_body = self.rfile.read(length) if length else b""
        self._raw_read = True
        return True

    def _read_body(self) -> bool:
        """Decode le corps d'un POST en objet JSON. Faux si invalide (400 deja envoye)."""
        if not self._read_raw(None):
            return False
        if not self.raw_body:
            return True
        try:
            body = json.loads(self.raw_body.decode("utf-8"))
        except ValueError:
            send_error_json(self, 400, "invalid_request_error", "corps JSON invalide")
            return False
        if not isinstance(body, dict):
            send_error_json(self, 400, "invalid_request_error", "le corps doit etre un objet JSON")
            return False
        self.body = body
        return True


def make_server(engine: Engine, host: str, port: int) -> _Server:
    """Construit le serveur sans le lancer. `port=0` : port libre, lu dans `server_address[1]`."""
    server = _Server((host, port), RequestHandler)
    server.engine = engine
    # Adresse reelle d'ecoute : `/admin/state` compare la configuration a ces valeurs.
    engine.bound(host, server.server_address[1])
    return server


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="python -m one.server", description="Serveur HTTP d'Odyssai-one.")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    args = parser.parse_args(argv)
    engine = Engine(cfg, config_path=default_path())
    engine.startup()
    server = make_server(engine, args.host, args.port)
    # Apres `make_server` : le port d'ecoute est connu. Sans effet hors mode `replica`.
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
