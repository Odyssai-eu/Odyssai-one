"""Superviseur du runner : lancement, attente de `ready`, arret."""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
from pathlib import Path

DEFAULT_RUNNER = Path(__file__).resolve().parents[1] / "vendor" / "runner.py"
STDERR_TAIL = 20


class RunnerError(Exception):
    """Le runner est mort avant `ready`, ou n'a pas repondu dans le delai."""


def runner_command(python: str, model_path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Commande et environnement du runner reel, en single-node."""
    env = {
        "MLX_WORLD_SIZE": "1",  # sans cette valeur le runner part en distribue
        "MLX_RANK": "0",
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODE": "tensor",
        "RUNNER_BATCH": "0",
        "HF_HUB_OFFLINE": "1",
        "MLX_METAL_FAST_SYNCH": "1",
    }
    return [str(python), str(DEFAULT_RUNNER)], env


class Runner:
    """Un processus runner. Etats : absent, loading, ready, stopping, error."""

    def __init__(self, command: list[str], env: dict[str, str]):
        self.command = command
        self.env = dict(env)
        self.state = "absent"
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        self._events: list[dict] = []
        self._stderr: list[str] = []
        self._ready = threading.Event()
        self._threads: list[threading.Thread] = []

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    @property
    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            try:
                event = json.loads(line)
            except ValueError:
                continue  # le runner et ses bibliotheques ecrivent parfois du texte libre
            if not isinstance(event, dict):
                continue
            with self._lock:
                self._events.append(event)
            if event.get("event") == "ready":
                self._ready.set()

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        for line in proc.stderr:
            with self._lock:
                self._stderr.append(line)
                del self._stderr[:-STDERR_TAIL]

    def _stderr_tail(self) -> str:
        for thread in self._threads:
            thread.join(timeout=2)  # le processus est mort : les tubes se vident vite
        with self._lock:
            return "".join(self._stderr)

    def start(self, timeout_s: float) -> dict:
        if self.alive:
            raise RunnerError("le runner tourne deja")
        self.state = "loading"
        self._ready.clear()
        with self._lock:
            self._events, self._stderr = [], []
        proc = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env={**os.environ, **self.env},
        )
        self._proc = proc
        self._threads = [
            threading.Thread(target=self._read_stdout, args=(proc,), daemon=True),
            threading.Thread(target=self._read_stderr, args=(proc,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        deadline = time.monotonic() + timeout_s
        # `wait` rend la main des que `ready` arrive ; le tour de boucle ne sert qu'a voir une mort.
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
        reason = "le runner est mort avant ready" if died else f"delai depasse ({timeout_s}s) avant ready"
        raise RunnerError(f"{reason}\n{self._stderr_tail()}")

    @staticmethod
    def _kill(proc: subprocess.Popen[str]) -> None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    def stop(self, grace_s: float = 10) -> None:
        """Demande l'arret et laisse `grace_s` au runner pour sortir de lui-meme.

        Le runner ecrit `bye` puis libere Metal et detruit ses objets : on attend la fin du
        processus, pas `bye`. Passe le delai, `terminate` puis `kill`.
        """
        proc = self._proc
        if proc is None or proc.poll() is not None:
            self.state = "absent"
            return
        self.state = "stopping"
        try:
            assert proc.stdin is not None
            proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            pass  # le runner est sorti entre `poll` et l'ecriture : c'est une fin normale
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            self._kill(proc)
        self.state = "absent"
