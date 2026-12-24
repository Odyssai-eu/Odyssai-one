"""Node token counter: since the last model load, and all-time total.

The total (`odo`) lives in a file next to the configuration: it survives reloads,
restarts and updates. Standard library.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

FILE_NAME = "tokens.json"


def _count(value) -> int:
    """A token count read from an event or a file: positive integer, otherwise 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0
    return int(value)


class TokenMeter:
    """Tokens in (`in`) and out (`out`). `path` None: nothing is read from or written to disk."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self._load = {"in": 0, "out": 0}
        self._odo = self._read()

    def _read(self) -> dict:
        if self.path is None:
            return {"in": 0, "out": 0}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {"in": _count(data["in"]), "out": _count(data["out"])}
        except FileNotFoundError:
            return {"in": 0, "out": 0}
        except (OSError, ValueError, KeyError, TypeError):
            # Unreadable file: set aside rather than overwritten, the total restarts from zero.
            try:
                os.replace(self.path, self.path.with_suffix(".json.unreadable"))
            except OSError:
                pass
            return {"in": 0, "out": 0}

    def _write(self) -> None:
        """Writes the total, via a temporary file then replacement. Called under `_lock`."""
        if self.path is None:
            return
        tmp = self.path.with_suffix(".json.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._odo), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            # Disk full or read-only folder: the in-memory counter stays accurate.
            pass

    def add(self, tokens_in=0, tokens_out=0) -> None:
        tokens_in, tokens_out = _count(tokens_in), _count(tokens_out)
        if not tokens_in and not tokens_out:
            return
        with self._lock:
            for counter in (self._load, self._odo):
                counter["in"] += tokens_in
                counter["out"] += tokens_out
            self._write()

    def count_done(self, event: dict) -> None:
        """Counts a runner's `done` event: `prompt_tokens` in, `ntoks` out."""
        self.add(event.get("prompt_tokens"), event.get("ntoks"))

    def count_usage(self, usage) -> None:
        """Counts the `usage` block of a decision response (`input_tokens`, `output_tokens`)."""
        if isinstance(usage, dict):
            self.add(usage.get("input_tokens"), usage.get("output_tokens"))

    def reset_load(self) -> None:
        """A model has just been loaded: the "since load" counter restarts from zero."""
        with self._lock:
            self._load = {"in": 0, "out": 0}

    def state(self) -> dict:
        with self._lock:
            return {"since_load": dict(self._load), "odo": dict(self._odo)}
