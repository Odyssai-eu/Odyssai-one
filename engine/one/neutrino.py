"""Detection of the external Neutrino-2 engine (launcher `fermion`, package fermion-research) and its draft.

Standard library only. No network requests: everything is resolved locally on disk.

A Neutrino-2 folder holds `config.json` (`"model_type": "neutrino2"`) and the weights `neutrino-2-mac.weights`
(no .safetensors). Its optional draft is in `drafter/`: `neutrino-2-draft-mac-v4.weights`
(preferred) or `neutrino-2-draft-mac.weights`. Without a draft, the bridge launches `fermion` with
`--no-spec`.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from one import config as one_config
from one.launcher import find_executable

# Explicit path to the `fermion` launcher, or `off`/`0`/`false` to disable Neutrino-2.
FERMION_ENV = "ODYSSAI_ONE_FERMION"
DEFAULT_LAUNCHER_PATHS = (
    Path.home() / ".local" / "bin" / "fermion",
    Path("/opt/homebrew/bin/fermion"),
    Path("/usr/local/bin/fermion"),
)
INSTALL_HINT = "uv tool install fermion-research"
MODEL_TYPE = "neutrino2"
# Fermion Community License 1.1, section 6: shown word for word to the users of the model.
ATTRIBUTION = "Powered by Neutrino, Fermion Research"
WEIGHTS = "neutrino-2-mac.weights"
DRAFTER_DIR = "drafter"
# Drafts, from newest to oldest.
DRAFTS = ("neutrino-2-draft-mac-v4.weights", "neutrino-2-draft-mac.weights")
# Only one `gen` at a time on a Mac.
NEUTRINO_SLOTS = 1


class EngineMissing(ValueError):
    """Neutrino-2 model without the `fermion` launcher on this Mac. The message is for the client."""


@dataclass(frozen=True)
class NeutrinoTarget:
    """Resolution for loading a model via fermion: launcher, weights, and draft (None without one)."""

    launcher: Path
    weights: Path
    draft: Path | None = None

    @property
    def slots(self) -> int:
        return NEUTRINO_SLOTS


def is_neutrino(path: Path | str) -> bool:
    """True if `path` is a Neutrino-2 folder: Neutrino-2 `config.json` and weights file present."""
    folder = Path(path)
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("model_type") == MODEL_TYPE and (folder / WEIGHTS).is_file()


def find_launcher(env: Mapping[str, str] | None = None) -> Path | None:
    """Executable path of the `fermion` launcher, or None if it is missing or disabled."""
    return find_executable("fermion", FERMION_ENV, DEFAULT_LAUNCHER_PATHS, env)


def find_draft(model_dir: Path | str) -> Path | None:
    """Draft file of `model_dir` (newest first), or None: fermion then runs without one."""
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
    """Return a `NeutrinoTarget` if `model_dir` is a Neutrino-2, None if it is not.

    Raises EngineMissing if it is one but the `fermion` launcher is missing.
    """
    folder = Path(model_dir)
    if not is_neutrino(folder):
        return None
    exe = launcher if launcher is not None else find_launcher(env)
    if exe is None:
        raise EngineMissing(
            "this model is a Neutrino-2: it requires the fermion engine, not found on this Mac "
            f"(install with `{INSTALL_HINT}`)"
        )
    return NeutrinoTarget(launcher=exe, weights=folder / WEIGHTS, draft=find_draft(folder))


def default_home(env: Mapping[str, str] | None = None) -> Path:
    """State folder for fermion, under the application folder."""
    environ = os.environ if env is None else env
    override = environ.get("ODYSSAI_ONE_HOME")
    base = Path(override).expanduser() if override else one_config.default_home()
    return base / "neutrino"
