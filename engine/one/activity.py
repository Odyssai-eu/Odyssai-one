"""Journal d'activite borne du serveur : chargements, requetes, arrets. Sur, entre threads."""

from __future__ import annotations

import collections
import threading
import time

KINDS = ("load", "loaded", "unload", "request", "done", "cancel", "error", "start", "stop")


class Activity:
    """Les `maxlen` derniers evenements. Chaque evenement porte un `seq` croissant, jamais reutilise."""

    def __init__(self, maxlen: int = 500):
        self._lock = threading.Lock()
        self._events: collections.deque[dict] = collections.deque(maxlen=maxlen)
        self._seq = 0

    def add(self, kind: str, detail: dict | None = None) -> int:
        if kind not in KINDS:
            raise ValueError(f"kind inconnu : {kind!r} (attendu : {', '.join(KINDS)})")
        with self._lock:
            self._seq += 1
            self._events.append({"seq": self._seq, "ts": time.time(), "kind": kind, "detail": detail or {}})
            return self._seq

    def since(self, seq: int = 0) -> list[dict]:
        """Les evenements de `seq` strictement superieur, dans l'ordre."""
        with self._lock:
            return [dict(event) for event in self._events if event["seq"] > seq]
