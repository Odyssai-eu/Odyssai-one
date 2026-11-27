"""Etat partage du serveur : runner courant, modele charge, derniere erreur. Aucun code HTTP ici."""

from __future__ import annotations

from one import VERSION
from one.config import Config
from one.supervisor import Runner

LOADED_STATES = ("ready", "busy")


class Engine:
    def __init__(self, config: Config, runner: Runner | None = None, model_id: str | None = None):
        self.config = config
        self.runner = runner
        self.model_id = model_id
        self.error: str | None = None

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
            "server": "running",
            "runner": runner.state if runner is not None else "absent",
            "model": self.model_id,
            "queue": runner.queue_depth if runner is not None else 0,
            "tps": runner.last_tps if runner is not None else None,
            "error": self.error,
        }
