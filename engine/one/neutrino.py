"""Detection du moteur externe Neutrino-2 (lanceur `fermion`, paquet fermion-research) et de son brouillon.

Bibliotheque standard seule. Aucune requete reseau : tout se resout localement sur le disque.

Un dossier Neutrino-2 porte `config.json` (`"model_type": "neutrino2"`) et les poids `neutrino-2-mac.weights`
(pas de .safetensors). Son brouillon, optionnel, est dans `drafter/` : `neutrino-2-draft-mac-v4.weights`
(prefere) ou `neutrino-2-draft-mac.weights`. Sans brouillon, le pont lance `fermion` avec `--no-spec`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from one import config as one_config
from one.launcher import find_executable

# Chemin explicite vers le lanceur `fermion`, ou `off`/`0`/`false` pour desactiver Neutrino-2.
FERMION_ENV = "ODYSSAI_ONE_FERMION"
DEFAULT_LAUNCHER_PATHS = (
    Path.home() / ".local" / "bin" / "fermion",
    Path("/opt/homebrew/bin/fermion"),
    Path("/usr/local/bin/fermion"),
)
INSTALL_HINT = "uv tool install fermion-research"
MODEL_TYPE = "neutrino2"
WEIGHTS = "neutrino-2-mac.weights"
DRAFTER_DIR = "drafter"
# Brouillons, du plus recent au plus ancien.
DRAFTS = ("neutrino-2-draft-mac-v4.weights", "neutrino-2-draft-mac.weights")
# Un seul `gen` a la fois sur un Mac.
NEUTRINO_SLOTS = 1


class EngineMissing(ValueError):
    """Modele Neutrino-2 sans le lanceur `fermion` sur ce Mac. Le message est pour le client."""


@dataclass(frozen=True)
class NeutrinoTarget:
    """Resolution pour charger un modele via fermion : lanceur, poids, et brouillon (None sans lui)."""

    launcher: Path
    weights: Path
    draft: Path | None = None

    @property
    def slots(self) -> int:
        return NEUTRINO_SLOTS


def is_neutrino(path: Path | str) -> bool:
    """Vrai si `path` est un dossier Neutrino-2 : `config.json` Neutrino-2 et fichier de poids present."""
    folder = Path(path)
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("model_type") == MODEL_TYPE and (folder / WEIGHTS).is_file()


def find_launcher(env: Mapping[str, str] | None = None) -> Path | None:
    """Chemin executable du lanceur `fermion`, ou None s'il est absent ou desactive."""
    return find_executable("fermion", FERMION_ENV, DEFAULT_LAUNCHER_PATHS, env)


def find_draft(model_dir: Path | str) -> Path | None:
    """Fichier du brouillon de `model_dir` (le plus recent d'abord), ou None : fermion tourne alors sans."""
    drafter = Path(model_dir) / DRAFTER_DIR
    for name in DRAFTS:
        candidate = drafter / name
        if candidate.is_file():
            return candidate.resolve()
    return None


def resolve_target(
    model_dir: Path | str,
    launcher: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> NeutrinoTarget | None:
    """Rend un `NeutrinoTarget` si `model_dir` est un Neutrino-2, None si ce n'en est pas un.

    Leve EngineMissing si c'en est un mais que le lanceur `fermion` manque.
    """
    folder = Path(model_dir)
    if not is_neutrino(folder):
        return None
    exe = launcher if launcher is not None else find_launcher(env)
    if exe is None:
        raise EngineMissing(
            "ce modèle est un Neutrino-2 : il exige le moteur fermion, introuvable sur ce Mac "
            f"(installer avec `{INSTALL_HINT}`)"
        )
    return NeutrinoTarget(launcher=exe, weights=folder / WEIGHTS, draft=find_draft(folder))


def default_home(env: Mapping[str, str] | None = None) -> Path:
    """Dossier d'etat de fermion, sous le dossier de l'application."""
    environ = os.environ if env is None else env
    override = environ.get("ODYSSAI_ONE_HOME")
    base = Path(override).expanduser() if override else one_config.default_home()
    return base / "neutrino"
