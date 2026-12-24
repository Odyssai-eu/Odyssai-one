"""Runner Neutrino-2 : pont JSONL (protocole Odyssai-one) vers le serveur externe `fermion serve neutrino-2`.

Bibliotheque standard seule. Reutilise le pont de `runner_splash` (sous-processus dans son groupe, relais SSE,
arret du groupe, SIGTERM) ; seules la commande, l'environnement et l'evenement `ready` changent.

Environnement :
    RUNNER_MODEL          dossier local du modele (requis)
    RUNNER_MODEL_ID       identifiant expose a fermion (defaut : nom du dossier)
    RUNNER_FERMION_BIN    chemin du lanceur `fermion` (requis)
    RUNNER_WEIGHTS        fichier des poids `neutrino-2-mac.weights` (requis)
    RUNNER_DRAFT_MODEL    fichier du brouillon (optionnel ; sans lui, fermion tourne avec --no-spec)
    RUNNER_FERMION_HOME   dossier d'etat de fermion (requis, cree au besoin)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from one.runner_splash import SplashBackend, run

FERMION_MODEL = "neutrino-2"
# Contexte demande a fermion : il le reduit de lui-meme pour tenir dans la memoire du Mac.
FERMION_CONTEXT = "131k"


class NeutrinoBackend(SplashBackend):
    """`fermion serve` : memes trames SSE que Splash, un seul modele et un seul brouillon eagle3."""

    ENGINE = "fermion"
    RUNNER = "runner_neutrino"

    def __init__(
        self,
        fermion_bin: str,
        model_path: str,
        model_id: str,
        weights: str,
        draft_path: str | None,
        home: str,
    ):
        super().__init__(
            splash_bin=fermion_bin, model_path=model_path, model_id=model_id, draft_path=draft_path
        )
        self.weights = weights
        self.home = home

    def _build_command(self, port: int) -> list[str]:
        cmd = [
            self.splash_bin,
            "serve",
            FERMION_MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--api-key",
            self.api_key,
            "--ctx",
            FERMION_CONTEXT,
        ]
        if self.draft_path is None:
            cmd.append("--no-spec")
        return cmd

    def _process_env(self) -> dict[str, str] | None:
        # `fermion` a son propre Python : celui de l'app ne doit pas l'orienter (PYTHONPATH, PYTHONHOME).
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}
        env.update(
            {
                "FERMION_NEUTRINO2_MODEL": self.weights,
                "FERMION_HOME": self.home,
                "FERMION_NO_PREFIX_AUTOWARM": "1",
                "HF_HUB_OFFLINE": "1",
            }
        )
        if self.draft_path is not None:
            env["FERMION_NEUTRINO2_SPEC"] = self.draft_path
        return env

    def ready_event(self, load_s: float) -> dict:
        return {
            "event": "ready",
            "rank": 0,
            "size": 1,
            "load_s": load_s,
            "speculative": self.draft_path is not None,
            "mtp": False,
            "drafter": {"kind": "eagle3"} if self.draft_path is not None else None,
            "backend": "neutrino",
        }


def _refuse(message: str) -> int:
    sys.stderr.write(f"runner_neutrino: {message}\n")
    return 2


def main() -> int:
    model_path = os.environ.get("RUNNER_MODEL", "")
    fermion_bin = os.environ.get("RUNNER_FERMION_BIN", "")
    weights = os.environ.get("RUNNER_WEIGHTS", "")
    draft_path = os.environ.get("RUNNER_DRAFT_MODEL", "")
    home = os.environ.get("RUNNER_FERMION_HOME", "")
    if not model_path or not Path(model_path).is_dir():
        return _refuse(f"RUNNER_MODEL invalide : {model_path!r}")
    if not fermion_bin or not Path(fermion_bin).is_file():
        return _refuse(f"RUNNER_FERMION_BIN invalide : {fermion_bin!r}")
    if not weights or not Path(weights).is_file():
        return _refuse(f"RUNNER_WEIGHTS invalide : {weights!r}")
    if draft_path and not Path(draft_path).is_file():
        return _refuse(f"RUNNER_DRAFT_MODEL invalide : {draft_path!r}")
    if not home:
        return _refuse("RUNNER_FERMION_HOME absent")
    Path(home).mkdir(parents=True, exist_ok=True)

    model_id = os.environ.get("RUNNER_MODEL_ID") or Path(model_path).name
    return run(NeutrinoBackend(fermion_bin, model_path, model_id, weights, draft_path or None, home))


if __name__ == "__main__":
    raise SystemExit(main())
