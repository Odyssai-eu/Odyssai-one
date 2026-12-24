"""Runner Splash: JSONL bridge (Odyssai-one protocol) to an external `splash serve` server.

Standard library only. Starts `splash serve` on a free loopback port in its own process
group, relays up to `RUNNER_SLOTS` `gen` requests in parallel to `/v1/chat/completions`,
translates SSE frames (text, reasoning, tool calls, usage and cache) into JSONL events, and
cleanly stops the Splash group on `stop` or end of stdin.

The runner does not outlive Splash: if `splash serve` dies while serving, it exits immediately with code 1.
The
supervisor then treats this end like that of any other runner.

The `splash.json` recipe in the model folder (see `one.splash`) adds its options to `splash serve` and can
name a Hub model, which Splash then serves instead of the folder weights, without `--model-dir` or
`--draft-model`. If it gives `--max-concurrent-requests` or an SSD cache option, it overrides the bridge's
value.

Environment:
    RUNNER_MODEL          local model folder (required)
    RUNNER_MODEL_ID       identifier exposed to Splash (default: folder name)
    RUNNER_SPLASH_BIN     path to the `splash` launcher (required)
    RUNNER_DRAFT_MODEL    local DFlash2 draft folder (required without a Hub model)
    RUNNER_SPLASH_CACHE   persistent SSD cache folder (optional)
    RUNNER_SPLASH_DISK    SSD cache disk cap, e.g. `16G` or `0` (default: `16G`)
    RUNNER_SLOTS          max concurrent requests passed to Splash (default: 4)
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from one.splash import (
    CACHE_OPTIONS,
    CONCURRENCY_OPTION,
    DEFAULT_CACHE_SIZE,
    SPLASH_SLOTS,
    RecipeError,
    SplashRecipe,
    read_recipe,
)

# Maximum wait for Splash to finish warming up (seconds).
STARTUP_WAIT_S = 540.0
POLL_INTERVAL_S = 0.25
STOP_GRACE_S = 5.0
# Time left for the last Splash lines to reach stderr after it dies.
DRAIN_WAIT_S = 1.0
STDERR_TAIL = 30


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _emit(stdout, lock: threading.Lock, event: dict) -> None:
    line = json.dumps(event, ensure_ascii=False) + "\n"
    with lock:
        stdout.write(line)
        stdout.flush()


def _note(stderr, message: str, runner: str = "runner_splash") -> None:
    stderr.write(f"{runner}: {message}\n")
    stderr.flush()


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


def build_splash_body(req: dict, model_id: str) -> dict:
    """Translates an Odyssai-one JSONL `gen` command into an OpenAI body for `splash serve`."""
    body: dict = {
        "model": model_id,
        "messages": req["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for key in ("tools", "tool_choice", "temperature", "top_p", "top_k", "min_p", "stop", "max_tokens"):
        if req.get(key) is not None:
            body[key] = req[key]
    enable_thinking = req.get("enable_thinking")
    effort = req.get("reasoning_effort")
    if enable_thinking is False:
        body["reasoning_effort"] = "none"
    elif isinstance(effort, str) and effort:
        body["reasoning_effort"] = effort
    return body


def _merge_tool_delta(accum: dict[int, dict], delta: dict) -> dict:
    """Accumulates an OpenAI `tool_calls` fragment and returns the normalized delta for `tool_delta`."""
    idx = int(delta.get("index", 0))
    fn = delta.get("function") or {}
    frag = fn.get("arguments") or ""
    existing = accum.get(idx)
    if existing is None:
        call_id = delta.get("id") or f"call_{secrets.token_hex(6)}"
        name = fn.get("name") or ""
        existing = {
            "id": call_id,
            "type": delta.get("type") or "function",
            "function": {"name": name, "arguments": ""},
        }
        accum[idx] = existing
        out = {
            "index": idx,
            "id": call_id,
            "type": existing["type"],
            "function": {"name": name, "arguments": frag},
        }
    else:
        if fn.get("name") and not existing["function"]["name"]:
            existing["function"]["name"] = fn["name"]
        out = {"index": idx, "function": {"arguments": frag}}
    existing["function"]["arguments"] += frag
    return out


def http_error_event(rid: str, status: int, body: str, engine: str = "splash") -> dict:
    """`error` event for a non-200 response from the external engine `engine`.

    A 400 is a rejection of the client request (prompt longer than the context...): the event keeps
    Splash's status, message, type and code, which the server returns as is. Other status:
    runner error (500).
    """
    event: dict = {"event": "error", "id": rid, "error": f"{engine} HTTP {status}: {body[:400]}"}
    if status != 400:
        return event
    event["status"] = 400
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError):
        err = None
    if isinstance(err, dict):
        event["error"] = str(err.get("message") or event["error"])
        event["type"] = str(err.get("type") or "invalid_request_error")
        if err.get("code"):
            event["code"] = str(err["code"])
    return event


class SplashBackend:
    """Lifecycle of the `splash serve` subprocess and HTTP calls over loopback.

    Subclassable for another OpenAI-compatible engine (see `runner_neutrino`): `ENGINE` names the
    engine in messages and the log, `RUNNER` the runner in notes; `_build_command`,
    `_process_env` and `ready_event` are overridden.
    """

    ENGINE = "splash"
    RUNNER = "runner_splash"

    def __init__(
        self,
        splash_bin: str,
        model_path: str,
        model_id: str,
        draft_path: str | None,
        cache_dir: str | None = None,
        cache_size: str = DEFAULT_CACHE_SIZE,
        max_concurrent: int = SPLASH_SLOTS,
        recipe: SplashRecipe | None = None,
    ):
        self.splash_bin = splash_bin
        self.model_path = model_path
        self.recipe = recipe = recipe or SplashRecipe()
        # Splash responds under the id it serves: the Hub's, or the one passed with `--model-dir`.
        self.model_id = recipe.hub_model or model_id
        self.draft_path = draft_path
        self.cache_dir = cache_dir
        self.cache_size = cache_size
        self.max_concurrent = max_concurrent
        self.port: int = 0
        self.api_key: str = secrets.token_hex(24)
        self._proc: subprocess.Popen[str] | None = None
        self._drain: threading.Thread | None = None
        self._tail: list[str] = []
        self._tail_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._sockets: dict[str, socket.socket] = {}
        self._cancelled: set[str] = set()

    def _build_command(self, port: int) -> list[str]:
        cmd = [self.splash_bin, "serve", "--model", self.model_id]
        if self.recipe.hub_model is None:
            cmd.extend(["--model-dir", self.model_path, "--draft-model", str(self.draft_path)])
        cmd.extend(
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key",
                self.api_key,
                "--idle-release",
                "off",
                "--no-webui",
            ]
        )
        names = self.recipe.names()
        if CONCURRENCY_OPTION not in names:
            cmd.extend([CONCURRENCY_OPTION, str(self.max_concurrent)])
        if names & CACHE_OPTIONS:
            pass  # the recipe sets the SSD cache on its own
        elif self.cache_size == "0":
            cmd.extend(["--max-cache-disk", "0"])
        elif self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            cmd.extend(
                [
                    "--persistent-cache",
                    "--cache-dir",
                    self.cache_dir,
                    "--max-cache-disk",
                    self.cache_size,
                ]
            )
        cmd.extend(self.recipe.serve_args)
        return cmd

    def _drain_logs(self, proc: subprocess.Popen[str], stderr) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self._tail_lock:
                self._tail.append(line)
                del self._tail[:-STDERR_TAIL]
            stderr.write(f"[{self.ENGINE}] {line}")
            stderr.flush()

    def _process_env(self) -> dict[str, str] | None:
        """Environment for `splash serve`: None to inherit the runner's."""
        return None

    def ready_event(self, load_s: float) -> dict:
        """`ready` event published when the engine responds on `/v1/models`."""
        return {
            "event": "ready",
            "rank": 0,
            "size": 1,
            "load_s": load_s,
            "speculative": True,
            "mtp": False,
            "drafter": {"kind": "dflash2"},
            "backend": "splash",
        }

    def start(self, stderr, timeout_s: float = STARTUP_WAIT_S) -> float:
        """Start `splash serve` and wait for `/v1/models`. Returns the load duration."""
        start_at = time.monotonic()
        self.port = _free_port()
        cmd = self._build_command(self.port)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=self._process_env(),
        )
        self._proc = proc
        self._drain = threading.Thread(target=self._drain_logs, args=(proc, stderr), daemon=True)
        self._drain.start()

        url = f"http://127.0.0.1:{self.port}/v1/models"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        deadline = start_at + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                with self._tail_lock:
                    detail = "".join(self._tail).strip()
                raise RuntimeError(f"{self.ENGINE} stopped (code {proc.returncode}): {detail}")
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        return round(time.monotonic() - start_at, 3)
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                pass
            time.sleep(POLL_INTERVAL_S)
        self.stop()
        raise RuntimeError(f"timeout ({timeout_s}s) while waiting for {self.ENGINE}")

    def wait_death(self) -> int | None:
        """Wait for Splash to exit. Returns its code if it died on its own, None if `stop` stopped it.

        Splash restarts only its native engine: the end of `splash serve` is therefore final.
        """
        proc = self._proc
        if proc is None:
            return None
        code = proc.wait()
        if self._proc is not proc:
            return None
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # an orphaned native engine would keep the model's memory
        except OSError:
            pass  # nobody left in the group
        if self._drain is not None:
            self._drain.join(timeout=DRAIN_WAIT_S)
        return code

    def stop(self) -> None:
        """Cleanly stops the whole Splash process group (SIGTERM then SIGKILL)."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait(timeout=5)

    def cancel(self, rid: str) -> None:
        """Interrupts the active HTTP request `rid`: cuts the socket to cancel on the engine side.

        `shutdown` and not `conn.close`: if the engine replies `Connection: close`, http.client has already
        dropped the
        connection and the response keeps the socket open.
        """
        with self._active_lock:
            self._cancelled.add(rid)
            sock = self._sockets.get(rid)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def stream_chat(self, req: dict, emit) -> None:
        """Runs a `gen` request on Splash and emits JSONL events up to the terminal one."""
        rid = str(req["id"])
        body = json.dumps(build_splash_body(req, self.model_id), ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        with self._active_lock:
            if rid in self._cancelled:
                self._cancelled.discard(rid)
                emit({"event": "done", "id": rid, "finish_reason": "cancelled", "ntoks": 0})
                return

        t0 = time.perf_counter()
        t_first: float | None = None
        ntoks = 0
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens: int | None = None
        finish_reason = "stop"
        tool_accum: dict[int, dict] = {}
        try:
            conn.connect()
            with self._active_lock:
                if rid in self._cancelled:
                    raise ConnectionAbortedError("request cancelled")
                self._sockets[rid] = conn.sock
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace").strip()
                emit(http_error_event(rid, resp.status, err_body, self.ENGINE))
                return

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload_text = line[5:].strip()
                if payload_text == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_text)
                except ValueError:
                    continue
                if "error" in chunk and isinstance(chunk["error"], dict):
                    msg = chunk["error"].get("message") or str(chunk["error"])
                    emit({"event": "error", "id": rid, "error": str(msg)})
                    return
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = usage["prompt_tokens"]
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = usage["completion_tokens"]
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                        cached_tokens = details["cached_tokens"]
                    elif isinstance(usage.get("cached_tokens"), int):
                        cached_tokens = usage["cached_tokens"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content_piece = delta.get("content") or ""
                if reasoning_piece or content_piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    ntoks += 1
                    ev: dict = {"event": "token", "id": rid, "ntoks": ntoks}
                    if reasoning_piece:
                        ev["reasoning"] = reasoning_piece
                    if content_piece:
                        ev["content"] = content_piece
                    emit(ev)
                for tc in delta.get("tool_calls") or ():
                    if t_first is None:
                        t_first = time.perf_counter()
                    ntoks += 1
                    merged = _merge_tool_delta(tool_accum, tc)
                    emit({"event": "tool_delta", "id": rid, "ntoks": ntoks, "call": merged})
            with self._active_lock:
                if rid in self._cancelled:  # a dropped socket reads as end of stream
                    raise ConnectionAbortedError("request cancelled")
        except Exception as err:
            with self._active_lock:
                cancelled = rid in self._cancelled
            if cancelled:
                emit(
                    {
                        "event": "done",
                        "id": rid,
                        "finish_reason": "cancelled",
                        "ntoks": ntoks,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                    }
                )
                return
            emit({"event": "error", "id": rid, "error": _one_line(err)})
            return
        finally:
            with self._active_lock:
                self._sockets.pop(rid, None)
                self._cancelled.discard(rid)
            try:
                conn.close()
            except OSError:
                pass

        final_ntoks = completion_tokens if completion_tokens is not None else ntoks
        elapsed = (time.perf_counter() - t_first) if t_first is not None else (time.perf_counter() - t0)
        tps = round(final_ntoks / elapsed, 1) if final_ntoks > 0 and elapsed > 0 else None
        tool_calls = [tool_accum[i] for i in sorted(tool_accum)]
        done: dict = {
            "event": "done",
            "id": rid,
            "finish_reason": "tool_calls" if tool_calls else finish_reason,
            "ntoks": final_ntoks,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "tool_calls": tool_calls,
            "tool_calls_streamed": len(tool_calls),
        }
        if tps is not None:
            done["tps"] = tps
        emit(done)


class Terminated(BaseException):
    """SIGTERM received: exits `serve` through its `finally`, which stops Splash."""


def _on_sigterm(signum, frame) -> None:
    # Quitting the app sends SIGTERM to the server and its subprocesses (`Process.terminate`), so here.
    # Splash lives in its own group: without this stop it would stay orphaned, with the model in memory.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # a second SIGTERM does not interrupt the shutdown
    raise Terminated


def serve(backend: SplashBackend, stdin, stdout, stderr) -> int:
    """Start Splash, serve JSONL commands in parallel, then stop Splash cleanly, including
    on `Terminated` (SIGTERM, see `main`)."""
    out_lock = threading.Lock()

    def emit(event: dict) -> None:
        _emit(stdout, out_lock, event)

    try:
        return _serve(backend, stdin, emit, stderr)
    finally:
        backend.stop()


def _serve(backend: SplashBackend, stdin, emit, stderr) -> int:
    def note(message: str) -> None:
        _note(stderr, message, backend.RUNNER)

    try:
        load_s = backend.start(stderr)
    except Exception as err:
        note(f"startup impossible ({type(err).__name__}): {_one_line(err)}")
        return 1

    emit(backend.ready_event(load_s))

    def exit_with_splash() -> None:
        code = backend.wait_death()
        if code is not None:
            note(f"{backend.ENGINE} died while serving (code {code})")
            os._exit(1)  # the main thread is blocked reading stdin

    threading.Thread(target=exit_with_splash, daemon=True).start()

    workers: list[threading.Thread] = []
    try:
        for raw_line in stdin:
            if not raw_line.strip():
                continue
            try:
                req = json.loads(raw_line)
            except ValueError:
                note("line ignored (not JSON)")
                continue
            if not isinstance(req, dict):
                continue
            cmd = req.get("cmd")
            rid = req.get("id")
            if cmd == "gen" and isinstance(rid, (str, int)):
                thread = threading.Thread(target=backend.stream_chat, args=(req, emit), daemon=True)
                thread.start()
                workers.append(thread)
                workers = [t for t in workers if t.is_alive()]
            elif cmd == "cancel" and isinstance(rid, (str, int)):
                backend.cancel(str(rid))
            elif cmd == "stop":
                break
            else:
                note(f"command ignored: {cmd!r}")
    finally:
        backend.stop()
    emit({"event": "bye"})
    return 0


def run(backend: SplashBackend) -> int:
    """Common end of runners: protocol on the original output descriptor, SIGTERM, engine shutdown.

    Descriptor 1 is reserved for the protocol: prints from the engine and libraries go to stderr.
    """
    protocole = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return serve(backend, sys.stdin, protocole, sys.stderr)
    except Terminated:
        return 0


def main() -> int:
    model_path = os.environ.get("RUNNER_MODEL", "")
    splash_bin = os.environ.get("RUNNER_SPLASH_BIN", "")
    draft_path = os.environ.get("RUNNER_DRAFT_MODEL", "")
    if not model_path or not Path(model_path).is_dir():
        sys.stderr.write(f"runner_splash: invalid RUNNER_MODEL: {model_path!r}\n")
        return 2
    if not splash_bin or not Path(splash_bin).is_file():
        sys.stderr.write(f"runner_splash: invalid RUNNER_SPLASH_BIN: {splash_bin!r}\n")
        return 2
    try:
        recipe = read_recipe(Path(model_path)) or SplashRecipe()
    except RecipeError as err:
        sys.stderr.write(f"runner_splash: {err}\n")
        return 2
    if recipe.hub_model is None and (not draft_path or not Path(draft_path).is_dir()):
        sys.stderr.write(f"runner_splash: invalid RUNNER_DRAFT_MODEL: {draft_path!r}\n")
        return 2

    model_id = os.environ.get("RUNNER_MODEL_ID") or Path(model_path).name
    cache_dir = os.environ.get("RUNNER_SPLASH_CACHE") or None
    cache_size = os.environ.get("RUNNER_SPLASH_DISK") or DEFAULT_CACHE_SIZE
    try:
        slots = max(1, int(os.environ.get("RUNNER_SLOTS", str(SPLASH_SLOTS))))
    except ValueError:
        slots = SPLASH_SLOTS

    return run(
        SplashBackend(
            splash_bin=splash_bin,
            model_path=model_path,
            model_id=model_id,
            draft_path=draft_path or None,
            cache_dir=cache_dir,
            cache_size=cache_size,
            max_concurrent=slots,
            recipe=recipe,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
