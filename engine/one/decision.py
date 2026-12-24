"""Decision model: folder probe and `decision_serve.py` server (`engine/vendor/decision/`).

No model logic in this file: the format, backend and routes come from that server.
"""

from __future__ import annotations

import collections
import http.client
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from one.supervisor import KILL_WAIT_S, unkillable_message

DECISION_SERVE = Path(__file__).resolve().parents[1] / "vendor" / "decision" / "decision_serve.py"
# Output lines kept for the error message of a server that dies or fails to load.
TAIL_LINES = 20
POLL_S = 0.2
# Inference routes of the decision server, relayed as-is by `DecisionServer.forward`.
FORWARD_PATHS = ("/v1/systemone", "/v1/evaluate")
FORWARD_TIMEOUT_S = 600
# Type returned when the decision server sends none.
DEFAULT_CONTENT_TYPE = "application/octet-stream"


# Backends whose loader executes NO code from the model folder: the code confirmation of
# `/admin/load` does not apply to them. `d3`: `D3MLX.__init__` does not call the upstream constructor (which
# imports `d3_fast.py` from the folder) and loads the tokenizer without `trust_remote_code` (verified in
# `engine/vendor/decision/d3/d3_mlx.py`). The other backends are not verified: they remain subject
# to the confirmation.
NO_MODEL_CODE_BACKENDS = frozenset({"d3"})


class DecisionError(Exception):
    """The decision server did not start (died, error, timeout, launch impossible)."""


# Time granted to output readers to finish (EOF when the process dies) before returning.
JOIN_S = 2


def _close(tube) -> None:
    """Closes a subprocess pipe. No-op if absent, already closed or broken."""
    if tube is None:
        return
    try:
        tube.close()
    except (OSError, ValueError):
        pass


def _failed(reason: str) -> dict:
    return {"ok": False, "error": reason}


def probe(python: str, model_dir: Path | str, script: Path = DECISION_SERVE, timeout_s: float = 20) -> dict:
    """Folder format, as the vendored server renders it: `ok` true or false, with `error`.

    Never raises: unreadable output, a non-zero exit code, a timeout or a missing interpreter
    give `{"ok": false, "error": ...}`.
    """
    try:
        done = subprocess.run(
            [str(python), str(script), "--probe", str(model_dir)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return _failed(f"model probe: timeout ({timeout_s} s)")
    except OSError as err:
        return _failed(f"model probe could not be launched: {err}")
    if done.returncode != 0:
        last = done.stderr.strip().splitlines()[-1:] or ["no message"]
        return _failed(f"model probe: exit code {done.returncode} ({last[0]})")
    try:
        obj = json.loads(done.stdout)
    except ValueError:
        return _failed("model probe: unreadable output")
    if not isinstance(obj, dict) or not isinstance(obj.get("ok"), bool):
        return _failed("model probe: unexpected response")
    return obj


class DecisionServer:
    """A `decision_serve.py` process. States: absent, loading, ready, stopping, error.

    Same contract as `Runner` for the `Engine`: `state`, `alive`, `returncode`, `queue_depth`, `last_tps`.
    """

    def __init__(
        self,
        python: str,
        model_dir: Path | str,
        port: int,
        name: str,
        script: Path = DECISION_SERVE,
        host: str = "127.0.0.1",
    ):
        self.python = str(python)
        self.model_dir = str(model_dir)
        self.port = port
        self.name = name
        self.script = Path(script)
        self.host = host
        self.state = "absent"
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
        self._threads: list[threading.Thread] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    @property
    def queue_depth(self) -> int:
        return 0

    @property
    def last_tps(self) -> None:
        return None

    def start(self, timeout_s: float) -> dict:
        """Starts the server and waits for `/health` to return 200. Returns its JSON. Raises `DecisionError`
        otherwise."""
        if self.alive:
            raise DecisionError("the decision server is already running")
        self.state = "loading"
        with self._lock:
            self._tail.clear()
        command = [
            self.python,
            str(self.script),
            "--model",
            self.model_dir,
            "--port",
            str(self.port),
            "--host",
            self.host,
            "--name",
            self.name,
        ]
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=dict(os.environ),
            )
        except OSError as err:
            self.state = "error"
            raise DecisionError(f"the decision server could not be started: {err}") from err
        self._proc = proc
        self._threads = [
            threading.Thread(target=self._read, args=(proc.stdout,), daemon=True),
            threading.Thread(target=self._read, args=(proc.stderr,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        deadline = time.monotonic() + timeout_s
        while True:
            if proc.poll() is not None:
                self.state = "error"
                raise DecisionError(f"the decision server died before becoming ready\n{self._tail_text()}")
            answer = self._health()
            if answer is not None:
                status, body = answer
                if status == 200 and body.get("ok") is True:
                    self.state = "ready"
                    return body
                if status == 503 and body.get("error"):
                    self._kill(proc)
                    self.state = "error"
                    self._join()
                    raise DecisionError(str(body["error"]))
            if time.monotonic() >= deadline:
                self._kill(proc)
                self.state = "error"
                raise DecisionError(f"timeout ({timeout_s} s) before ready\n{self._tail_text()}")
            time.sleep(POLL_S)

    def forward(
        self,
        path: str,
        raw_body: bytes,
        content_type: str | None,
        timeout_s: float = FORWARD_TIMEOUT_S,
    ) -> tuple[int, str, bytes]:
        """Relays `raw_body` as-is to `POST <base_url><path>`. Returns (status, Content-Type, body).

        An error status from the decision server is returned as-is, without exception. Raises
        `DecisionError` if the server is unreachable, does not respond within `timeout_s`, or responds
        without a readable body. Raises `ValueError` for a route that is not an inference route.
        """
        if path not in FORWARD_PATHS:
            raise ValueError(f"unknown decision route: {path!r}")
        parts = urlsplit(self.base_url)
        headers = {"Content-Length": str(len(raw_body))}
        if content_type:
            headers["Content-Type"] = content_type
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout_s)
        try:
            conn.request("POST", path, body=raw_body, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            ctype = resp.getheader("Content-Type") or DEFAULT_CONTENT_TYPE
            return resp.status, ctype, body
        except (OSError, http.client.HTTPException) as err:
            raise DecisionError(f"decision server unreachable or silent: {err}") from err
        finally:
            conn.close()

    def stop(self, grace_s: float = 10) -> None:
        """Terminates the process: `terminate`, wait `grace_s`, then `kill`. No-op without a process."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            self.state = "absent"
            self._join()
            return
        self.state = "stopping"
        proc.terminate()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                self.state = "error"
                raise DecisionError(unkillable_message(proc.pid)) from None
        self._join()
        self.state = "absent"

    def _read(self, stream) -> None:
        """Reads an output stream to its end, keeping the last lines. Death of a ready server: error.

        The reader owns its pipe: it closes it at EOF, i.e. when the process exits.
        """
        try:
            for line in stream:
                with self._lock:
                    self._tail.append(line)
        finally:
            _close(stream)
        with self._lock:
            if self.state == "ready" and self._proc is not None and self._proc.poll() is not None:
                self.state = "error"

    def _join(self) -> None:
        """Waits for the readers to finish, hence for their pipes to close. Call outside `_lock`."""
        for thread in self._threads:
            thread.join(timeout=JOIN_S)

    def _tail_text(self) -> str:
        self._join()  # the process is dead: the pipes drain quickly
        with self._lock:
            return "".join(self._tail)

    def _health(self) -> tuple[int, dict] | None:
        """GET /health: (status, JSON body), or None if the server is not listening yet."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            raw = resp.read()
        except (OSError, http.client.HTTPException):
            return None
        finally:
            conn.close()
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        return resp.status, body if isinstance(body, dict) else {}

    @staticmethod
    def _kill(proc: subprocess.Popen[str]) -> None:
        """`terminate`, then `kill`. Raises DecisionError if the process survives SIGKILL."""
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise DecisionError(unkillable_message(proc.pid)) from None
