#!/usr/bin/env python3
"""Fake `splash serve`: HTTP server on `--port`, with a child that plays the native engine.

Like the real one, it runs as two processes in the same group: this server, and a child that inherits its
outputs. Both pids are written to `FAKE_SPLASH_PIDS` (one line: server, child).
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
        print("fake splash: request served", file=sys.stderr, flush=True)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        chunk = {"choices": [{"delta": {"content": "hello"}, "finish_reason": "stop"}]}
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
