"""Lookup of an external launcher (`splash`, `fermion`): environment variable, PATH, usual locations.

Standard library only. No network requests.
"""

from __future__ import annotations

import os
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path

# Values of the environment variable that disable an external engine.
DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none"})


def find_executable(
    name: str,
    env_var: str,
    default_paths: Iterable[Path],
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Executable path of the `name` launcher, or None if it is absent or disabled.

    `env_var`: explicit path, or `off`/`0`/`false` to disable. Without it: the PATH, then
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
