"""Neutrino-2 runner: JSONL bridge (Odyssai-one protocol) to the external server `fermion serve neutrino-2`.

Standard library only. Reuses the `runner_splash` bridge (subprocess in its own group, SSE relay,
group shutdown, SIGTERM); only the command, the environment and the `ready` event change.

Environment:
    RUNNER_MODEL          local model folder (required)
    RUNNER_MODEL_ID       identifier exposed to fermion (default: folder name)
    RUNNER_FERMION_BIN    path to the `fermion` launcher (required)
    RUNNER_WEIGHTS        weights file `neutrino-2-mac.weights` (required)
    RUNNER_DRAFT_MODEL    draft file (optional; without it, fermion runs with --no-spec)
    RUNNER_FERMION_HOME   fermion state folder (required, created if needed)
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from one.runner_splash import SplashBackend, run

FERMION_MODEL = "neutrino-2"
# Context requested from fermion: it shrinks it itself to fit in the Mac's memory.
FERMION_CONTEXT = "131k"


class NeutrinoBackend(SplashBackend):
    """`fermion serve`: same SSE frames as Splash, a single model and a single eagle3 draft."""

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
        # `fermion` has its own Python: the app's must not steer it (PYTHONPATH, PYTHONHOME).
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
        return _refuse(f"RUNNER_MODEL invalid: {model_path!r}")
    if not fermion_bin or not Path(fermion_bin).is_file():
        return _refuse(f"RUNNER_FERMION_BIN invalid: {fermion_bin!r}")
    if not weights or not Path(weights).is_file():
        return _refuse(f"RUNNER_WEIGHTS invalid: {weights!r}")
    if draft_path and not Path(draft_path).is_file():
        return _refuse(f"RUNNER_DRAFT_MODEL invalid: {draft_path!r}")
    if not home:
        return _refuse("RUNNER_FERMION_HOME missing")
    Path(home).mkdir(parents=True, exist_ok=True)

    model_id = os.environ.get("RUNNER_MODEL_ID") or Path(model_path).name
    return run(NeutrinoBackend(fermion_bin, model_path, model_id, weights, draft_path or None, home))


if __name__ == "__main__":
    raise SystemExit(main())
