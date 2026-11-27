"""Routage HTTP et serialisation JSON. Aucun etat ici : il vit dans `Engine`.

Ajouter une route = une ligne dans `ROUTES`, plus la fonction qui l'implemente.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import urlsplit

from one import VERSION, chat
from one.app import Engine
from one.config import load as load_config
from one.supervisor import RunnerError


def send_json(handler: RequestHandler, status: int, obj: Any) -> None:
    body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def send_error_json(handler: RequestHandler, status: int, type_: str, message: str) -> None:
    send_json(handler, status, {"error": {"message": message, "type": type_}})


def _health(handler: RequestHandler) -> None:
    send_json(handler, 200, {"status": "ok", "version": VERSION})


def _models(handler: RequestHandler) -> None:
    send_json(handler, 200, {"object": "list", "data": handler.server.engine.models()})


def _admin_state(handler: RequestHandler) -> None:
    send_json(handler, 200, handler.server.engine.state())


def _chat_completions(handler: RequestHandler) -> None:
    engine = handler.server.engine
    if handler.body is None:
        send_error_json(handler, 400, "invalid_request_error", "corps JSON requis")
        return
    if not engine.loaded():
        send_error_json(handler, 503, "no_model_loaded", "aucun modele charge")
        return
    try:
        req = chat.build_runner_request(handler.body)
    except chat.BadRequest as err:
        send_error_json(handler, 400, "invalid_request_error", str(err))
        return
    if chat.wants_stream(handler.body):
        _stream_chat(handler, engine, req, handler.body)
        return
    try:
        events = engine.runner.generate(req)
    except RunnerError as err:
        send_error_json(handler, 503, "no_model_loaded", str(err))
        return
    try:
        payload = chat.build_response(req["id"], engine.model_id, events, int(time.time()))
    except chat.RunnerFailure as err:
        send_error_json(handler, 500, "runner_error", str(err))
        return
    send_json(handler, 200, payload)


# Erreurs d'ecriture qui signifient : le client est parti.
CLIENT_GONE = (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)


def _stream_chat(handler: RequestHandler, engine: Engine, req: dict, body: dict) -> None:
    """Reponse SSE : une trame par fragment, puis [DONE]. Sans Content-Length : fin = fermeture."""
    try:
        events = engine.runner.generate(req)
    except RunnerError as err:
        send_error_json(handler, 503, "no_model_loaded", str(err))
        return
    chunks = chat.stream_chunks(req["id"], engine.model_id, events, int(time.time()), chat.wants_usage(body))
    try:
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.end_headers()
        for obj in chunks:
            handler.wfile.write(chat.sse(obj))
            handler.wfile.flush()
        handler.wfile.write(chat.SSE_DONE)
        handler.wfile.flush()
    except CLIENT_GONE:
        # Le client est parti : on annule, puis on vide la file d'evenements sans rien ecrire.
        chunks.close()
        engine.runner.cancel(req["id"])
        for _ in events:
            pass


ROUTES: dict[tuple[str, str], Callable[[RequestHandler], None]] = {
    ("GET", "/health"): _health,
    ("GET", "/v1/models"): _models,
    ("GET", "/admin/state"): _admin_state,
    ("POST", "/v1/chat/completions"): _chat_completions,
}


class _Server(ThreadingHTTPServer):
    engine: Engine


class RequestHandler(BaseHTTPRequestHandler):
    body: dict[str, Any] | None = None  # corps JSON d'un POST ; None si vide ou autre methode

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
        if method == "POST" and not self._read_body():
            return
        path = urlsplit(self.path).path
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
    return server


def main(argv: list[str] | None = None) -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(prog="python -m one.server", description="Serveur HTTP d'Odyssai-one.")
    parser.add_argument("--host", default=cfg.host)
    parser.add_argument("--port", type=int, default=cfg.port)
    args = parser.parse_args(argv)
    server = make_server(Engine(cfg), args.host, args.port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
