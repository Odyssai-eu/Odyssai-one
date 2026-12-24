"""Recherche d'un lanceur externe (`splash`, `fermion`) : variable d'environnement, PATH, emplacements usuels.

Bibliotheque standard seule. Aucune requete reseau.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

# Valeurs de la variable d'environnement qui desactivent un moteur externe.
DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none"})


def find_executable(
    name: str,
    env_var: str,
    default_paths: Iterable[Path],
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Chemin executable du lanceur `name`, ou None s'il est absent ou desactive.

    `env_var` : chemin explicite, ou `off`/`0`/`false` pour desactiver. Sans elle : le PATH, puis
    `default_paths`.
    """
    environ = os.environ if env is None else env
    raw = environ.get(env_var)
    if raw is not None:
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in DISABLED_VALUES:
            return None
        candidate = Path(cleaned).expanduser()
        return candidate if candidate.is_file() and os.access(candidate, os.X_OK) else None

    found = shutil.which(name, path=environ.get("PATH"))
    if found:
        return Path(found)
    for candidate in default_paths:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None
