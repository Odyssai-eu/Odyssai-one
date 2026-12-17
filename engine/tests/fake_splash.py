#!/usr/bin/env python3
"""Faux `splash serve` : serveur HTTP sur `--port`, avec un enfant qui joue le moteur natif.

Comme le vrai, il tourne en deux processus du meme groupe : ce serveur, et un enfant qui herite de ses
sorties. Les deux pids sont ecrits dans `FAKE_SPLASH_PIDS` (une ligne : serveur, enfant).
"""

import json
import os
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):  # noqa: A002
        pass

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers.get("Content-Length", "0")))
        print("faux splash : requete servie", file=sys.stderr, flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk = {"choices": [{"delta": {"content": "salut"}, "finish_reason": "stop"}]}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode())


def main() -> None:
    port = int(sys.argv[sys.argv.index("--port") + 1])
    native = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    with open(os.environ["FAKE_SPLASH_PIDS"], "w", encoding="utf-8") as out:
        out.write(f"{os.getpid()} {native.pid}")
    server.serve_forever()


if __name__ == "__main__":
    main()
