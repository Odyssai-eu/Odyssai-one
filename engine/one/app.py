"""Etat partage du serveur : runner courant, modele charge, derniere erreur, journal. Aucun code HTTP ici."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Iterator
from pathlib import Path

from one import VERSION
from one.activity import Activity
from one.config import Config
from one.supervisor import Runner, RunnerError, runner_command

LOADED_STATES = ("ready", "busy")


class Busy(Exception):
    """Un chargement est en cours, et l'action demandee doit attendre. Renvoyee en 409."""


class Stopped(Exception):
    """Le serveur est arrete (POST /admin/stop) : plus d'inference. Renvoyee en 503."""


def _default_runner_factory(path: str) -> Runner:
    return Runner(*runner_command(sys.executable, path))


class Engine:
    def __init__(
        self,
        config: Config,
        runner: Runner | None = None,
        model_id: str | None = None,
        runner_factory: Callable[[str], Runner] | None = None,
        load_timeout_s: float = 600.0,
    ):
        self.config = config
        self.runner = runner
        self.model_id = model_id
        self.error: str | None = None
        self.runner_factory = runner_factory or _default_runner_factory
        self.load_timeout_s = load_timeout_s
        self.activity = Activity()
        self.accepting = True
        self._lock = threading.RLock()
        self._loading = False
        self._thread: threading.Thread | None = None

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    def loaded(self) -> bool:
        return self.runner is not None and self.model_id is not None and self.runner.state in LOADED_STATES

    def models(self) -> list[dict]:
        if not self.loaded():
            return []
        return [{"id": self.model_id, "object": "model", "owned_by": "odyssai-one"}]

    def state(self) -> dict:
        runner = self.runner
        return {
            "version": VERSION,
            "mode": self.config.mode,
            "server": "running" if self.accepting else "stopped",
            "runner": runner.state if runner is not None else "absent",
            "model": self.model_id,
            "queue": runner.queue_depth if runner is not None else 0,
            "tps": runner.last_tps if runner is not None else None,
            "error": self.error,
        }

    # --- cycle de vie du modele -------------------------------------------------------------

    def load(self, path: str) -> str:
        """Lance le chargement en arriere-plan et rend tout de suite l'id du modele (nom du dossier)."""
        folder = Path(path)
        if not folder.is_dir():
            raise ValueError(f"dossier de modele introuvable : {path}")
        model_id = folder.name
        with self._lock:
            if self._loading:
                raise Busy("un chargement est deja en cours")
            self._loading = True
            self.activity.add("load", {"model": model_id})
            self._thread = threading.Thread(target=self._load_worker, args=(path, model_id), daemon=True)
            self._thread.start()
        return model_id

    def _load_worker(self, path: str, model_id: str) -> None:
        try:
            with self._lock:
                old, old_id = self.runner, self.model_id
                self.runner, self.model_id, self.error = None, None, None
            if old is not None:
                old.stop()
                self.activity.add("unload", {"model": old_id})
            runner = self.runner_factory(path)
            # Affecte avant `start` : pendant le chargement, /admin/state montre le runner `loading`.
            with self._lock:
                self.runner = runner
                self.model_id = model_id
            try:
                runner.start(self.load_timeout_s)
            except RunnerError as err:
                with self._lock:
                    self.error = str(err)
                self.activity.add("error", {"message": str(err)})
                return
            self.activity.add("loaded", {"model": model_id})
        finally:
            with self._lock:
                self._loading = False

    def wait_loaded(self, timeout: float) -> bool:
        """Attend la fin du chargement en cours, au plus `timeout` s. Vrai si plus rien ne charge."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.loading

    def unload(self) -> None:
        with self._lock:
            if self._loading:
                raise Busy("un chargement est en cours")
            runner, model_id = self.runner, self.model_id
            if runner is None:
                return
            runner.stop()
            self.runner = None
            self.model_id = None
            self.activity.add("unload", {"model": model_id})

    def cancel(self, request_id: str | None = None) -> None:
        with self._lock:
            if self.runner is not None:
                self.runner.cancel(request_id)
            self.activity.add("cancel", {"id": request_id})

    def stop(self) -> None:
        """Refuse les nouvelles inferences ; le modele reste charge."""
        with self._lock:
            self.accepting = False
            self.activity.add("stop")

    def start(self) -> None:
        with self._lock:
            self.accepting = True
            self.activity.add("start")

    def shutdown(self) -> None:
        """Attend un chargement en cours (au plus 5 s), puis arrete le runner. Appele a l'arret du serveur."""
        self.wait_loaded(5)
        with self._lock:
            runner = self.runner
        if runner is not None:
            runner.stop()

    # --- inference ----------------------------------------------------------------------------

    def generate(self, req: dict) -> Iterator[dict]:
        """Point d'entree unique de l'inference. Leve `Stopped` ou `RunnerError` avant tout flux.

        Rend les evenements du runner ; au terminal, journalise `done` ou `error`.
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("serveur arrete")
            if not self.loaded():
                raise RunnerError("aucun modele charge")
            events = self.runner.generate(req)
            self.activity.add("request", {"id": req["id"]})
        return self._relay(events, req["id"])

    def _relay(self, events: Iterator[dict], request_id: str) -> Iterator[dict]:
        for event in events:
            kind = event.get("event")
            # Journal avant de rendre le terminal : il est ecrit meme si le consommateur s'arrete la.
            if kind == "done":
                self.activity.add(
                    "done",
                    {
                        "id": request_id,
                        "finish_reason": event.get("finish_reason"),
                        "tokens": event.get("ntoks"),
                        "tps": event.get("tps"),
                    },
                )
            elif kind == "error":
                self.activity.add(
                    "error", {"id": request_id, "message": str(event.get("error", "erreur du runner"))}
                )
            yield event
