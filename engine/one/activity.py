"""Bounded activity log for the server: loads, requests, stops. Thread-safe."""

from __future__ import annotations

import collections
import threading
import time

KINDS = ("load", "loaded", "unload", "request", "done", "cancel", "error", "start", "stop")


class Activity:
    """The last `maxlen` events. Each event carries a monotonically increasing `seq`, never reused."""

    def __init__(self, maxlen: int = 500):
        self._lock = threading.Lock()
        self._events: collections.deque[dict] = collections.deque(maxlen=maxlen)
        self._seq = 0

    def add(self, kind: str, detail: dict | None = None) -> int:
        if kind not in KINDS:
            raise ValueError(f"unknown kind: {kind!r} (expected: {', '.join(KINDS)})")
        with self._lock:
            self._seq += 1
            self._events.append({"seq": self._seq, "ts": time.time(), "kind": kind, "detail": detail or {}})
            return self._seq

    def since(self, seq: int = 0) -> list[dict]:
        """The events with a `seq` strictly greater than the given one, in order."""
        with self._lock:
            return [dict(event) for event in self._events if event["seq"] > seq]
