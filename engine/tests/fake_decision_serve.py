#!/usr/bin/env python3
"""Faux `decision_serve.py` : meme ligne de commande, comportement pilote par des fichiers du dossier modele.

--probe <dossier>                     : ecrit `<dossier>/probe.json` tel quel sur stdout, ou
                                        {"ok": false, "error": "not a decision model"} s'il n'existe pas.
--model <dossier> --port N --host H --name A
                                      : sert GET /health selon `<dossier>/mode.txt` (defaut `ok`) :
    ok    : 503 loading pendant 0,2 s, puis 200 ;
    slow  : 503 loading pour toujours ;
    fail  : 503 avec "error": "load failed: boom" apres 0,1 s ;
    die   : une ligne sur stderr, sortie avec le code 1 avant d'ecouter.
  POST /v1/systemone et POST /v1/evaluate rendent {"echo": <corps recu>, "model": A}. Pilotes par le corps
  JSON recu (champs lus avant l'echo, qui les contient aussi) :
    "fail": <code>       : repond ce code HTTP avec {"error": "refused by fake"} ;
    "slow": <secondes>   : attend avant de repondre ;
    "raw": true          : repond le corps non JSON b"plain text", Content-Type text/plain ;
    "echo_raw": true     : ajoute "echo_raw": <corps brut recu, en texte> a la reponse d'echo, pour
                           prouver le relais octet pour octet. Absent sans ce drapeau : la reponse
                           d'echo reste {"echo", "model"}.
  SIGTERM : sortie propre.
"""

import json
import signal
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

OK_DELAY_S = 0.2
FAIL_DELAY_S = 0.1
RAW_REPLY = b"plain text"


def probe(folder: str) -> None:
    path = Path(folder) / "probe.json"
    if path.exists():
        print(path.read_text(encoding="utf-8").strip(), flush=True)
    else:
        print(json.dumps({"ok": False, "error": "not a decision model"}), flush=True)


def make_handler(mode: str, name: str, started: float):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002 - signature de la classe de base
            pass

        def _send(self, status: int, obj: dict) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path not in ("/health", "/v1/health"):
                self._send(404, {"ok": False, "error": "not found"})
                return
            elapsed = time.monotonic() - started
            if mode == "fail" and elapsed >= FAIL_DELAY_S:
                self._send(503, {"ok": False, "loading": False, "error": "load failed: boom"})
            elif mode == "ok" and elapsed >= OK_DELAY_S:
                self._send(200, {"ok": True, "model": name, "backend": "fake", "kind": "decision"})
            else:
                self._send(503, {"ok": False, "loading": True, "error": None})

        def do_POST(self) -> None:
            if self.path not in ("/v1/systemone", "/v1/evaluate"):
                self._send(404, {"ok": False, "error": "not found"})
                return
            raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            try:
                echo = json.loads(raw)
            except ValueError:
                echo = raw.decode("utf-8", "replace")
            pilot = echo if isinstance(echo, dict) else {}
            if "fail" in pilot:
                self._send(int(pilot["fail"]), {"error": "refused by fake"})
                return
            if "slow" in pilot:
                time.sleep(float(pilot["slow"]))
            if pilot.get("raw") is True:
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(RAW_REPLY)))
                self.end_headers()
                self.wfile.write(RAW_REPLY)
                return
            reply = {"echo": echo, "model": name}
            if pilot.get("echo_raw") is True:
                reply["echo_raw"] = raw.decode("utf-8", "replace")
            self._send(200, reply)

    return Handler


def serve(folder: str, port: int, host: str, name: str) -> None:
    mode_file = Path(folder) / "mode.txt"
    mode = mode_file.read_text(encoding="utf-8").strip() if mode_file.exists() else "ok"
    if mode == "die":
        print("faux decision_serve : erreur au demarrage", file=sys.stderr, flush=True)
        sys.exit(1)
    started = time.monotonic()
    server = ThreadingHTTPServer((host, port), make_handler(mode, name, started))
    print(f"fake decision_serve listening on {host}:{port} name={name}", flush=True)

    def terminate(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, terminate)
    try:
        server.serve_forever()
    finally:
        server.server_close()


def main(argv: list[str]) -> None:
    if argv[:1] == ["--probe"] and len(argv) == 2:
        probe(argv[1])
        return
    if argv[:1] == ["--model"]:
        opts = dict(zip(argv[::2], argv[1::2], strict=False))
        serve(opts["--model"], int(opts["--port"]), opts["--host"], opts["--name"])
        return
    print(f"usage invalide : {argv}", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
