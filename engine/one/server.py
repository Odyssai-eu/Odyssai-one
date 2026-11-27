"""Routage HTTP et serialisation JSON. Aucun etat ici : il vit dans `Engine`.

Ajouter une route = une ligne dans `ROUTES`, plus la fonction qui l'implemente.
Les routes `/admin/*` ne repondent qu'aux appels de bouclage (voir `_is_loopback`).
"""

from __future__ import annotations

import argparse
import hmac
import json
import sys
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from one import VERSION, anthropic, chat, reasoning
from one.app import Busy, Engine, Stopped, TooLarge, UntrustedCode, is_loopback
from one.config import default_home, default_path
from one.config import load as load_config
from one.download import DownloadBusy, NotEnoughDisk, UnknownModel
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
    send_json(handler, 200, {"status": "ok", "version": VERSION})


def _models(handler: RequestHandler) -> None:
    send_json(handler, 200, {"object": "list", "data": handler.server.engine.models()})


def _admin_state(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.state())


def _admin_models_local(handler: RequestHandler) -> None:
    send_json(handler, 200, {"models": handler.server.engine.local_models()})


def _admin_config_get(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.public_config())


def _admin_catalog(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.catalog_view())


def _admin_catalog_refresh(handler: RequestHandler) -> None:
    engine = handler.server.engine
    engine.catalog.refresh()
    send_json(handler, 200, engine.catalog_view())


# Seuls reglages modifiables par POST /admin/config.
CONFIG_KEYS = ("autoload", "publish", "api_key")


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
    try:
        model_id = handler.server.engine.load(model, force=force, allow_code=allow_code)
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
    send_json(handler, 202, {"status": "loading", "model": model_id})


def _admin_unload(handler: RequestHandler) -> None:
    try:
        handler.server.engine.unload()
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


def _admin_download(handler: RequestHandler) -> None:
    model_id = (handler.body or {}).get("id")
    if not isinstance(model_id, str) or not model_id:
        send_error_json(handler, 400, "invalid_request_error", "id : identifiant du catalogue requis")
        return
    try:
        state = handler.server.engine.download(model_id)
    except UnknownModel as err:
        send_error_json(handler, 404, "unknown_model", str(err))
    except DownloadBusy as err:
        send_error_json(handler, 409, "busy", str(err))
    except NotEnoughDisk as err:
        send_json(
            handler,
            507,
            {
                "error": {
                    "type": "not_enough_disk",
                    "message": str(err),
                    "needed_bytes": err.needed_bytes,
                    "free_bytes": err.free_bytes,
                }
            },
        )
    else:
        send_json(handler, 202, state)


def _admin_downloads(handler: RequestHandler) -> None:
    send_json(handler, 200, {"downloads": handler.server.engine.downloads.list()})


def _admin_download_cancel(handler: RequestHandler) -> None:
    model_id = (handler.body or {}).get("id")
    if not isinstance(model_id, str) or not model_id:
        send_error_json(handler, 400, "invalid_request_error", "id : identifiant du catalogue requis")
        return
    send_json(handler, 200, {"cancelled": handler.server.engine.downloads.cancel(model_id)})


def _admin_peers(handler: RequestHandler) -> None:
    send_json(handler, 200, {"peers": handler.server.engine.peers()})


def _admin_activity(handler: RequestHandler) -> None:
    try:
        since = int(handler.query.get("since", "0"))
    except ValueError:
        send_error_json(handler, 400, "invalid_request_error", "since : un entier attendu")
        return
    send_json(handler, 200, {"events": handler.server.engine.activity.since(since)})


def _open_events(
    handler: RequestHandler,
    engine: Engine,
    req: dict,
    fail: Callable[[RequestHandler, int, str, str], None] = send_error_json,
) -> Iterator[dict] | None:
    """Ouvre la generation. Envoie la 503 (au format `fail`) et rend None si elle ne peut pas demarrer."""
    try:
        return engine.generate(req)
    except Stopped as err:
        fail(handler, 503, "server_stopped", str(err))
    except RunnerError as err:
        fail(handler, 503, "no_model_loaded", str(err))
    return None


def _anthropic_unavailable(handler: RequestHandler, status: int, type_: str, message: str) -> None:
    """503 d'un arret ou d'un manque de modele, au format Anthropic : `overloaded_error` dans les deux cas."""
    send_json(handler, status, anthropic.error_body("overloaded_error", message))


def _chat_completions(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if handler.body is None:
        send_error_json(handler, 400, "invalid_request_error", "corps JSON requis")
        return
    model = engine.think_model()
    try:
        req = chat.build_runner_request(handler.body, model)
    except chat.BadRequest as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    splitter = reasoning.Splitter(model, *chat.thinking_params(handler.body))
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
    engine = handler.server.engine
    if handler.body is None:
        send_json(handler, 400, anthropic.error_body("invalid_request_error", "corps JSON requis"))
        return
    model = engine.think_model()
    try:
        body = anthropic.to_chat_body(handler.body)
        req = chat.build_runner_request(body, model)
    except chat.BadRequest as err:
        send_json(handler, 400, anthropic.error_body("invalid_request_error", str(err)))
        return
    splitter = reasoning.Splitter(model, *chat.thinking_params(body))
    message_id = anthropic.message_id()
    events = _open_events(handler, engine, req, _anthropic_unavailable)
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


ROUTES: dict[tuple[str, str], Callable[[RequestHandler], None]] = {
    ("GET", "/health"): _health,
    ("GET", "/v1/models"): _models,
    ("GET", "/admin/state"): _admin_state,
    ("GET", "/admin/activity"): _admin_activity,
    ("GET", "/admin/peers"): _admin_peers,
    ("GET", "/admin/models/local"): _admin_models_local,
    ("GET", "/admin/config"): _admin_config_get,
    ("POST", "/admin/config"): _admin_config_set,
    ("GET", "/admin/catalog"): _admin_catalog,
    ("POST", "/admin/catalog/refresh"): _admin_catalog_refresh,
    ("POST", "/admin/load"): _admin_load,
    ("POST", "/admin/download"): _admin_download,
    ("GET", "/admin/downloads"): _admin_downloads,
    ("POST", "/admin/download/cancel"): _admin_download_cancel,
    ("POST", "/admin/unload"): _admin_unload,
    ("POST", "/admin/cancel"): _admin_cancel,
    ("POST", "/admin/stop"): _admin_stop,
    ("POST", "/admin/start"): _admin_start,
    ("POST", "/v1/chat/completions"): _chat_completions,
    ("POST", "/v1/messages"): _messages,
}


class _Server(ThreadingHTTPServer):
    engine: Engine


class RequestHandler(BaseHTTPRequestHandler):
    body: dict[str, Any] | None = None  # corps JSON d'un POST ; None si vide ou autre methode
    query: dict[str, str] = {}  # premiere valeur de chaque parametre de la chaine de requete

    def log_message(self, format: str, *args: Any) -> None:
        """Pas de trace par requete sur stderr."""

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
        parts = urlsplit(self.path)
        path = parts.path
        if path.startswith("/admin/") and not _is_loopback(self.client_address[0]):
            send_error_json(self, 403, "forbidden", "reserve aux appels locaux")
            return
        # Controle d'acces avant la lecture du corps et avant le routage.
        api_key = self.server.engine.config.api_key
        if api_key and path.startswith("/v1/") and not _key_matches(self, api_key):
            _send_unauthorized(self, path)
            return
        if method == "POST" and not self._read_body():
            return
        self.query = {key: values[0] for key, values in parse_qs(parts.query).items()}
        route = ROUTES.get((method, path))
        if route is None:
            send_error_json(self, 404, "not_found", f"route inconnue : {method} {path}")
            return
        route(self)

    def _read_body(self) -> bool:
        """Lit le corps d'un POST et le decode en objet JSON. Faux si invalide (400 deja envoye)."""
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0:
            send_error_json(self, 400, "invalid_request_error", "Content-Length invalide")
            return False
        raw = self.rfile.read(length) if length else b""
        if not raw:
            return True
        try:
            body = json.loads(raw.decode("utf-8"))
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
    engine.listen_host = host
    engine.listen_port = server.server_address[1]
    return server


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="python -m one.server", description="Serveur HTTP d'Odyssai-one.")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    args = parser.parse_args(argv)
    # Pas d'ecoute reseau sans secret : refus avant toute creation de moteur ou chargement de modele.
    exposed = not (_is_loopback(args.host) or args.host == "localhost")
    if exposed and not cfg.api_key and not cfg.cluster_secret:
        sys.stderr.write(
            f"refus d'écouter sur {args.host} sans clé d'API ni secret de grappe : "
            "définir api_key dans la configuration, ou écouter sur 127.0.0.1\n"
        )
        return 2
    engine = Engine(cfg, config_path=default_path(), cache_dir=default_home() / "cache")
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
