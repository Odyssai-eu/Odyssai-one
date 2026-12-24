"""Runner supervisor: launch, wait for `ready`, generation queue, stop."""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

from one.neutrino import NEUTRINO_SLOTS

DEFAULT_RUNNER = Path(__file__).resolve().parents[1] / "vendor" / "runner.py"
# mlx-vlm runner: launched by the interpreter that carries mlx-vlm, for a model that has a drafter.
VLM_RUNNER = Path(__file__).resolve().parents[1] / "vlm" / "runner_vlm.py"
# Embeddings runner: same interpreter as the drafter (mlx-vlm), mlx-embeddings imported by it.
EMBED_RUNNER = Path(__file__).resolve().parents[1] / "vlm" / "runner_embed.py"
# Splash runner: same Python as the server (standard library only), drives `splash serve`.
SPLASH_RUNNER = Path(__file__).resolve().parent / "runner_splash.py"
# Neutrino-2 runner: same Python as the server, drives `fermion serve neutrino-2` (one request at a time).
NEUTRINO_RUNNER = Path(__file__).resolve().parent / "runner_neutrino.py"
STDERR_TAIL = 20
# Short delay granted to reader threads to finish (EOF) before closing the remaining pipes.
STOP_GRACE_S = 2
# Delay granted to a process after SIGKILL. Beyond that, it is stuck in the kernel (seen 2026-12-11:
# runner in state `E` after a Metal job that never finished): we report it, we do not wait for it.
KILL_WAIT_S = 10
TERMINAL_EVENTS = ("done", "error")
# Number of generations run concurrently by the runner in batch mode (continuous batching).
BATCH_SIZE = 8
# Sliding window of instantaneous throughput (activity): tokens generated over the last 2 seconds.
THROUGHPUT_WINDOW_S = 2.0


class RunnerError(Exception):
    """The runner died before `ready`, or did not respond within the timeout."""


def unkillable_message(pid: int) -> str:
    return (
        f"process {pid} does not die after SIGKILL (stuck in the kernel, "
        "often a GPU job that never finishes): restart the Mac"
    )


def runner_command(
    python: str, model_path: str | Path, batch: bool = False
) -> tuple[list[str], dict[str, str]]:
    """Command and environment of the real runner, single-node. `batch`: runner batch mode."""
    env = {
        "MLX_WORLD_SIZE": "1",  # without this value the runner starts in distributed mode
        "MLX_RANK": "0",
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODE": "tensor",
        "RUNNER_BATCH": "1" if batch else "0",
        "RUNNER_BATCH_SIZE": str(BATCH_SIZE),
        "HF_HUB_OFFLINE": "1",
        # Without it the per-request throughput is halved (measured 2026-12-11, LFM3 8-bit in batch).
        "MLX_METAL_FAST_SYNCH": "1",
    }
    return [str(python), str(DEFAULT_RUNNER)], env


def drafter_runner_command(
    python: str, model_path: str | Path, draft_path: str | Path | None = None
) -> tuple[list[str], dict[str, str]]:
    """Command and environment of the mlx-vlm runner (`VLM_RUNNER`), with or without a drafter.

    `draft_path`: speculative drafter folder, or None for a model without a draft (vision model
    only). Without a draft, `RUNNER_DRAFT_MODEL` is not set.

    No `MLX_METAL_FAST_SYNCH` here: with it speculative generation freezes in `mx.async_eval`
    (measured on Mac mini M4, mlx 0.32.3: 4 hangs out of 8, 0 out of 8 without; see ml-explore/mlx#3830,
    #3142).
    """
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "HF_HUB_OFFLINE": "1",
    }
    if draft_path is not None:
        env["RUNNER_DRAFT_MODEL"] = str(Path(draft_path).expanduser().resolve())
    return [str(python), str(VLM_RUNNER)], env


def embed_runner_command(python: str, model_path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Command and environment of the embeddings runner, with the embeddings model folder."""
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "HF_HUB_OFFLINE": "1",
    }
    return [str(python), str(EMBED_RUNNER)], env


def _runner_pythonpath() -> str:
    """PYTHONPATH of a runner that imports the `one` package (`engine/` folder first)."""
    engine_root = str(Path(__file__).resolve().parents[1])
    existing_pp = os.environ.get("PYTHONPATH", "")
    return f"{engine_root}{os.pathsep}{existing_pp}" if existing_pp else engine_root


def splash_runner_command(
    python: str,
    model_path: str | Path,
    model_id: str,
    splash_bin: str | Path,
    draft_path: str | Path | None,
    cache_dir: str | Path | None = None,
    cache_size: str = "16G",
    slots: int = 4,
) -> tuple[list[str], dict[str, str]]:
    """Command and environment for the Splash runner (`SPLASH_RUNNER`), with SSD cache and concurrency.

    `draft_path` is None for a Hub model (recipe `splash.json`): Splash takes the draft of its
    family.
    """
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODEL_ID": model_id,
        "RUNNER_SPLASH_BIN": str(Path(splash_bin).expanduser().resolve()),
        "RUNNER_SPLASH_DISK": cache_size,
        "RUNNER_SLOTS": str(max(1, slots)),
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": _runner_pythonpath(),
    }
    if draft_path is not None:
        env["RUNNER_DRAFT_MODEL"] = str(Path(draft_path).expanduser().resolve())
    if cache_dir is not None:
        env["RUNNER_SPLASH_CACHE"] = str(Path(cache_dir).expanduser().resolve())
    return [str(python), str(SPLASH_RUNNER)], env


def neutrino_runner_command(
    python: str,
    model_path: str | Path,
    model_id: str,
    target_launcher: str | Path,
    weights: str | Path,
    draft: str | Path | None,
    home: str | Path,
) -> tuple[list[str], dict[str, str]]:
    """Command and environment for the Neutrino-2 runner (`NEUTRINO_RUNNER`), with the `fermion` launcher.

    `draft` is None for a model without a draft: fermion then runs with `--no-spec`.
    """
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODEL_ID": model_id,
        "RUNNER_FERMION_BIN": str(Path(target_launcher).expanduser().resolve()),
        "RUNNER_WEIGHTS": str(Path(weights).expanduser().resolve()),
        "RUNNER_FERMION_HOME": str(Path(home).expanduser().resolve()),
        "RUNNER_SLOTS": str(NEUTRINO_SLOTS),
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": _runner_pythonpath(),
    }
    if draft is not None:
        env["RUNNER_DRAFT_MODEL"] = str(Path(draft).expanduser().resolve())
    return [str(python), str(NEUTRINO_RUNNER)], env


def _close(tube) -> None:
    """Closes a subprocess tube. No-op if it is absent, already closed or broken."""
    if tube is None:
        return
    try:
        tube.close()
    except (OSError, ValueError):
        pass


def _iter_queue(q: queue.Queue[dict]) -> Iterator[dict]:
    """Yields the events of a request up to its terminal event, terminal included."""
    while True:
        event = q.get()
        yield event
        if event.get("event") in TERMINAL_EVENTS:
            return


class Runner:
    """A runner process. States: absent, loading, ready, busy, stopping, error."""

    def __init__(self, command: list[str], env: dict[str, str], clock=time.monotonic):
        self.command = command
        self.env = dict(env)
        # Instantaneous throughput clock; injectable for tests (default: `time.monotonic`).
        self._clock = clock
        # Number of simultaneous `gen`: RUNNER_SLOTS if set, otherwise BATCH_SIZE in batch mode or 1.
        raw_slots = self.env.get("RUNNER_SLOTS")
        if raw_slots is not None and raw_slots.isdigit() and int(raw_slots) >= 1:
            self.slots = int(raw_slots)
        else:
            self.slots = BATCH_SIZE if self.batch else 1
        self.state = "absent"
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._events: list[dict] = []
        self._stderr: list[str] = []
        self._ready = threading.Event()
        self._threads: list[threading.Thread] = []
        # Generation queue, protected by `_lock`. `_queues` holds every unfinished request,
        # active or waiting; each has its own event queue.
        self._active: set[str] = set()
        self._waiting: collections.deque[dict] = collections.deque()
        self._queues: dict[str, queue.Queue[dict]] = {}
        self._last_tps: float | None = None
        # Activity, protected by `_lock`: per active request {phase, done, total, ntoks}; sliding
        # window of (timestamp, tokens added); timestamp of the first token of the active period.
        self._progress: dict[str, dict] = {}
        self._window: collections.deque[tuple[float, int]] = collections.deque()
        self._decode_since: float | None = None
        # `ready` event of the current process, or None. Protected by `_lock`.
        self._ready_event: dict | None = None
        # Called with each `done` event from the runner (node token counter), or None.
        self.on_done: Callable[[dict], None] | None = None

    @property
    def batch(self) -> bool:
        """True if this runner runs in batch mode (`RUNNER_BATCH=1` in its environment)."""
        return self.env.get("RUNNER_BATCH") == "1"

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    @property
    def error(self) -> str | None:
        """Cause of death of a runner that was ready: exit code and end of stderr. None otherwise.

        A startup failure is not here: `start` raises it.
        """
        with self._lock:
            if self.state != "error" or self._ready_event is None:
                return None
            return f"the runner died (code {self.returncode})\n{''.join(self._stderr)}".rstrip()

    @property
    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    @property
    def queue_depth(self) -> int:
        """Number of waiting requests, excluding the active request."""
        with self._lock:
            return len(self._waiting)

    @property
    def last_tps(self) -> float | None:
        with self._lock:
            return self._last_tps

    @property
    def activity(self) -> dict:
        """Live activity: active and queued requests, prefill, generated tokens, throughput.

        `prefill` is the sum of (done, total) of active requests in prefill, None otherwise.
        `tps` is the throughput over the sliding window, None when nothing is active.
        """
        with self._lock:
            now_value = self._clock()
            self._purger(now_value)
            actives = [self._progress[r] for r in self._active if r in self._progress]
            pre = [p for p in actives if p["phase"] == "prefill"]
            prefill = None
            if pre:
                prefill = {"done": sum(p["done"] for p in pre), "total": sum(p["total"] for p in pre)}
            return {
                "active": len(self._active),
                "waiting": len(self._waiting),
                "prefill": prefill,
                "decode_tokens": sum(p["ntoks"] for p in actives),
                "tps": self._throughput(now_value) if self._active else None,
            }

    @property
    def ready(self) -> dict | None:
        """`ready` event of the current process (it carries e.g. `drafter`), or None before `ready`."""
        with self._lock:
            return self._ready_event

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # the runner and its libraries sometimes write free text
                if not isinstance(event, dict):
                    continue
                with self._lock:
                    if proc is not self._proc:
                        return  # old process: it no longer touches the current runner
                    self._events.append(event)
                    if event.get("event") == "ready":
                        self._ready_event = event
                        self._ready.set()
                    self._dispatch(event)
        finally:
            _close(proc.stdout)  # the reader owns its pipe: it closes it at the end of its loop
        with self._lock:
            if proc is self._proc and self.state not in ("stopping", "absent"):
                self.state = "error"
                self._fail_all("runner died")
        self._release(proc)

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                with self._lock:
                    self._stderr.append(line)
                    del self._stderr[:-STDERR_TAIL]
        finally:
            _close(proc.stderr)  # only closes once read to EOF: `_stderr_tail` reads it again

    def _stderr_tail(self) -> str:
        for thread in self._threads:
            thread.join(timeout=2)  # the process is dead: the pipes drain quickly
        with self._lock:
            return "".join(self._stderr)

    def _release(self, proc: subprocess.Popen[str]) -> None:
        """Closes stdin of a process once reaped. Must be called outside `_lock`: the readers take it.

        Waits for the process to end for at most `STOP_GRACE_S`. A process still alive keeps its pipe
        until the next pass here (stop, start). Stdout and stderr are closed by their
        readers at EOF: we join the readers briefly, never closing a pipe being read.
        """
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            return
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=STOP_GRACE_S)
        with self._lock:
            _close(proc.stdin)

    def start(self, timeout_s: float) -> dict:
        if self.alive:
            raise RunnerError("the runner is already running")
        self.state = "loading"
        self._ready.clear()
        with self._lock:
            self._ready_event = None
        if self._proc is not None:
            self._release(self._proc)  # old process: `alive` is false, so it is reaped
        with self._lock:
            self._events, self._stderr = [], []
            self._active = set()
            self._waiting.clear()
            self._queues.clear()
            self._last_tps = None
            self._reset_activity()
        try:
            proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env={**os.environ, **self.env},
            )
        except OSError as err:
            self.state = "error"
            raise RunnerError(f"the runner could not be started: {err}") from err
        self._proc = proc
        self._threads = [
            threading.Thread(target=self._read_stdout, args=(proc,), daemon=True),
            threading.Thread(target=self._read_stderr, args=(proc,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        deadline = time.monotonic() + timeout_s
        # `wait` returns as soon as `ready` arrives; the loop turn only serves to detect a death.
        while not self._ready.wait(min(0.05, max(0.0, deadline - time.monotonic()))):
            if proc.poll() is not None or time.monotonic() >= deadline:
                break
        if self._ready.is_set():
            self.state = "ready"
            return next(e for e in self.events if e.get("event") == "ready")

        died = proc.poll() is not None
        if not died:
            self._kill(proc)
        self.state = "error"
        reason = "the runner died before ready" if died else f"timeout ({timeout_s}s) before ready"
        tail = self._stderr_tail()  # reads stderr before its reader closes it
        self._release(proc)
        raise RunnerError(f"{reason}\n{tail}")

    @staticmethod
    def _kill(proc: subprocess.Popen[str]) -> None:
        """`terminate`, then `kill`. Raises RunnerError if the process survives SIGKILL."""
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise RunnerError(unkillable_message(proc.pid)) from None

    def stop(self, grace_s: float = 10) -> None:
        """Requests shutdown and gives the runner `grace_s` to exit on its own.

        The runner writes `bye` then releases Metal and destroys its objects: we wait for the
        process to end, not for `bye`. Past the delay, `terminate` then `kill`.
        Active or queued requests receive a `runner stopped` error.
        """
        proc = self._proc
        with self._lock:
            is_alive = proc is not None and proc.poll() is None
            self.state = "stopping" if is_alive else "absent"
            self._fail_all("runner stopped")
        if proc is None:
            return
        if is_alive:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass  # the runner exited between `poll` and the write: this is a normal end
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    self._kill(proc)
                except RunnerError:
                    self.state = "error"
                    raise
            self.state = "absent"
        self._release(proc)

    def generate(self, request: dict) -> Iterator[dict]:
        """Queues the request and yields its events, from the first through the terminal one.

        Only one `gen` command is sent to the runner at a time. If the runner is dead, the iterator
        yields a single `runner died` error; if the runner is absent or stopping, raises RunnerError.
        """
        req = dict(request)
        if not req.get("id"):
            req["id"] = uuid.uuid4().hex
        rid = req["id"]
        if not isinstance(rid, str):
            raise TypeError("request id: a string expected")
        json.dumps(req)  # a non-serializable field fails here, before any queueing
        with self._lock:
            if self.state in ("absent", "stopping", "loading"):
                raise RunnerError(f"runner unavailable (state {self.state})")
            if self.state in ("ready", "busy") and not self.alive:
                self.state = "error"
                self._fail_all("runner died")
            if self.state == "error":
                dead: queue.Queue[dict] = queue.Queue()
                dead.put({"event": "error", "id": rid, "error": "runner died"})
                return _iter_queue(dead)
            if rid in self._queues:
                raise RunnerError(f"request {rid!r} already in progress")
            q: queue.Queue[dict] = queue.Queue()
            self._queues[rid] = q
            self._waiting.append(req)
            self._advance()
        return _iter_queue(q)

    def cancel(self, request_id: str | None = None) -> None:
        """Cancels the active request (default) or a queued request.

        Active: `cancel` goes to the runner, which yields the `done`. Queued: it leaves the queue without
        sending anything, and its iterator yields a single `done` `cancelled`. Unknown id: nothing.
        """
        with self._lock:
            if request_id is None:
                for target in list(self._active):
                    if not self._send({"cmd": "cancel", "id": target}):
                        self.state = "error"
                        self._fail_all("runner died")
                        return
                return
            if request_id in self._active:
                if not self._send({"cmd": "cancel", "id": request_id}):
                    self.state = "error"
                    self._fail_all("runner died")
                return
            for req in self._waiting:
                if req["id"] == request_id:
                    self._waiting.remove(req)
                    q = self._queues.pop(request_id)
                    q.put({"event": "done", "id": request_id, "finish_reason": "cancelled"})
                    return

    def _advance(self) -> None:
        """Starts the next requests as long as an active slot remains. Called under `_lock`."""
        while len(self._active) < self.slots and self._waiting:
            req = self._waiting.popleft()
            self._active.add(req["id"])
            self._progress[req["id"]] = {"phase": None, "done": 0, "total": 0, "ntoks": 0}
            self.state = "busy"
            if not self._send({"cmd": "gen", **req}):
                self.state = "error"
                self._fail_all("runner died")
                return
        if not self._active and self.state == "busy":
            self.state = "ready"

    def _dispatch(self, event: dict) -> None:
        """Routes a runner event to its request's queue. Called under `_lock`."""
        if event.get("event") == "done":
            if event.get("tps") is not None:
                self._last_tps = event["tps"]
            # Before routing by request: a cancelled generation still consumed its tokens.
            if self.on_done is not None:
                self.on_done(event)
        rid = event.get("id")
        q = self._queues.get(rid) if isinstance(rid, str) else None
        if q is None:
            return
        self._track(rid, event)
        if event.get("event") in TERMINAL_EVENTS:
            # State updated before the terminal event: the consumer never sees a late `ready`.
            del self._queues[rid]
            self._progress.pop(rid, None)
            if rid in self._active:
                self._active.discard(rid)
                self._advance()
            if not self._active:
                self._reset_activity()
        q.put(event)

    def _track(self, rid: str, event: dict) -> None:
        """Updates the counters of an active request from its event. Called under `_lock`.

        An event without `ntoks` (old runner) only moves the phase, never the counter.
        """
        progress = self._progress.get(rid) if rid in self._active else None
        if progress is None:
            return
        name_ = event.get("event")
        if name_ == "progress" and event.get("phase") == "prefill":
            progress["phase"] = "prefill"
            progress["done"] = int(event.get("processed") or 0)
            progress["total"] = int(event.get("total") or 0)
            return
        if name_ in ("token", "progress", "tool_delta", "done") and isinstance(event.get("ntoks"), int):
            progress["phase"] = "decode"
            n = event["ntoks"]
            if not isinstance(n, bool) and n > progress["ntoks"]:
                now_value = self._clock()
                if self._decode_since is None:
                    self._decode_since = now_value
                self._window.append((now_value, n - progress["ntoks"]))
                progress["ntoks"] = n

    def _purger(self, now_value: float) -> None:
        """Removes from the window the additions older than `THROUGHPUT_WINDOW_S`. Called under `_lock`."""
        while self._window and self._window[0][0] < now_value - THROUGHPUT_WINDOW_S:
            self._window.popleft()

    def _throughput(self, now_value: float) -> float:
        """Tokens in the window divided by its duration: `THROUGHPUT_WINDOW_S`, or the time elapsed since the
        first token if the period is shorter. Called under `_lock`."""
        if self._decode_since is None:
            return 0.0
        duration = min(THROUGHPUT_WINDOW_S, now_value - self._decode_since)
        if duration <= 0:
            return 0.0
        return round(sum(d for _, d in self._window) / duration, 1)

    def _reset_activity(self) -> None:
        """Resets the activity counters (nothing in progress anymore). Called under `_lock`."""
        self._progress.clear()
        self._window.clear()
        self._decode_since = None

    def _fail_all(self, message: str) -> None:
        """Ends the active request and all queued ones with an error. Called under `_lock`.

        The caller sets `state` before calling: the consumer that sees the error also sees the state.
        """
        pending = list(self._queues.items())
        self._queues.clear()
        self._active = set()
        self._waiting.clear()
        self._reset_activity()
        for rid, q in pending:
            q.put({"event": "error", "id": rid, "error": message})

    def _send(self, obj: dict) -> bool:
        """Write a JSON line to the runner's stdin. False if the pipe is broken."""
        proc = self._proc
        if proc is None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            return False
        return True
