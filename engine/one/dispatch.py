"""Dispatch of inference between the master runner and ready replicas (master in replica mode).

The master picks a target (`LOCAL` or a replica), then relays the request as-is to the replica, on
the signed mirror route `/cluster<path>`. The response is copied to the client without buffering. No
inference logic here: the replica handles the mirror route with the same functions as the public route.
"""

from __future__ import annotations

import http.client
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from one.cluster_auth import sign
from one.discovery import ipv4_host

# Name of the "master runner" target.
LOCAL = "local"
# Sessions kept for affinity: beyond that, the oldest is evicted.
MAX_SESSIONS = 10_000
# Connection timeout to the replica. The read timeout (`timeout_s` of `relay`) covers the rest.
CONNECT_TIMEOUT_S = 5.0
# Maximum size of a block read then copied: an SSE stream does not wait for a block to be full.
COPY_BLOCK = 64 * 1024
# Replica statuses that mean "not served": the request is replayed elsewhere, nothing is written.
RETRY_STATUSES = (502, 503, 504)
# Replica response headers copied to the client (Connection: close is always added).
RELAYED_HEADERS = ("Content-Type", "Content-Length", "Cache-Control")
# Prefix of the signed mirror routes.
MIRROR_PREFIX = "/cluster"


def _count(value: Any) -> int:
    """A counter coming from a probe: integer, otherwise 0."""
    return value if type(value) is int else 0


class Dispatcher:
    """Picks the target of each request. Thread-safe.

    `replicas()` returns the elements of `Registry.list()`. `local_ready()` says whether the master runner
    serves, and `local_slots()` how many requests it runs concurrently. `now` is the monotonic clock
    (injectable for tests); affinity expires `affinity_ttl_s` after a session's last request.

    Affinity: a session keeps its target as long as that target has a free slot (load < slots). When full,
    the request goes to the least loaded target and the session attaches to it: a request never waits
    behind a long generation while another target is free.
    """

    def __init__(
        self,
        replicas: Callable[[], list[dict]],
        local_ready: Callable[[], bool],
        affinity_ttl_s: float = 1800,
        local_slots: Callable[[], int] = lambda: 1,
        now: Callable[[], float] = time.monotonic,
    ):
        self._replicas = replicas
        self._local_ready = local_ready
        self._local_slots = local_slots
        self._ttl = affinity_ttl_s
        self._now = now
        self._lock = threading.Lock()
        # In-flight requests entrusted by this dispatcher, per target.
        self._inflight: dict[str, int] = {}
        # Requests served successfully, per target.
        self._served: dict[str, int] = {}
        # session -> (target, expiry). Order: from oldest use to most recent.
        self._affinity: OrderedDict[str, tuple[str, float]] = OrderedDict()

    # --- reading target state ------------------------------------------------------------------------

    def _slots(self) -> dict[str, int]:
        """Slots of each target: those of the master runner, those announced by each replica (1 if
        the replica does not announce any)."""
        slots = {LOCAL: max(1, _count(self._local_slots()))}
        for view in self._replicas():
            slots[view["name"]] = max(1, _count(view.get("slots")))
        return slots

    def _snapshot(self) -> tuple[dict[str, int], dict[str, int]]:
        """(eligible targets -> probed queue, probed queue of each known replica).

        LOCAL has no probed queue: its load is the one this dispatcher entrusted to it.
        """
        eligible: dict[str, int] = {}
        queues: dict[str, int] = {}
        if self._local_ready():
            eligible[LOCAL] = 0
        for view in self._replicas():
            name = view["name"]
            queues[name] = _count(view.get("queue"))
            if view.get("status") == "ok" and view.get("phase") == "ready":
                eligible[name] = queues[name]
        return eligible, queues

    # --- selection -----------------------------------------------------------------------------------

    def _purge_locked(self, now: float) -> None:
        """Drop expired affinities, then evict the oldest beyond `MAX_SESSIONS`."""
        while self._affinity:
            _, (_, expires_at) = next(iter(self._affinity.items()))
            if expires_at > now:
                break
            self._affinity.popitem(last=False)
        while len(self._affinity) > MAX_SESSIONS:
            self._affinity.popitem(last=False)

    def _choose_locked(
        self,
        bases: dict[str, int],
        slots: dict[str, int],
        session_id: str | None,
        exclude: frozenset[str],
        now: float,
    ) -> str | None:
        """Choose the target among `bases` (target -> probed queue), `slots` giving each one's slots.
        Under `_lock`."""
        self._purge_locked(now)

        def load(name: str) -> int:
            return self._inflight.get(name, 0) + bases[name]

        target = None
        if session_id is not None:
            held = self._affinity.get(session_id)
            if held is not None and held[0] in bases and held[0] not in exclude:
                if load(held[0]) < slots.get(held[0], 1):
                    target = held[0]
        if target is None:
            options = [name for name in bases if name not in exclude]
            if not options:
                return None
            target = min(options, key=lambda name: (load(name), name != LOCAL, name))
        if session_id is not None:
            self._affinity[session_id] = (target, now + self._ttl)
            self._affinity.move_to_end(session_id)
            self._purge_locked(now)
        return target

    def pick(self, session_id: str | None, exclude: frozenset[str] = frozenset()) -> str | None:
        """Target for a request, without counting anything. `None` if no target is eligible."""
        bases, _ = self._snapshot()
        slots = self._slots()
        with self._lock:
            return self._choose_locked(bases, slots, session_id, exclude, self._now())

    def claim(self, session_id: str | None, exclude: frozenset[str] = frozenset()) -> str | None:
        """`pick` and `begin` in one step, under the lock: two simultaneous requests don't land
        on the same target before the first one's load is counted. Must be finished with `end`."""
        bases, _ = self._snapshot()
        slots = self._slots()
        with self._lock:
            target = self._choose_locked(bases, slots, session_id, exclude, self._now())
            if target is not None:
                self._inflight[target] = self._inflight.get(target, 0) + 1
            return target

    # --- counting ------------------------------------------------------------------------------------

    def begin(self, target: str) -> None:
        with self._lock:
            self._inflight[target] = self._inflight.get(target, 0) + 1

    def end(self, target: str, ok: bool) -> None:
        """End of a request handed to `target`. `ok` counts a served request."""
        with self._lock:
            left = self._inflight.get(target, 0) - 1
            if left > 0:
                self._inflight[target] = left
            else:
                self._inflight.pop(target, None)
            if ok:
                self._served[target] = self._served.get(target, 0) + 1

    def targets(self) -> list[dict]:
        """Eligible targets or ones that have already served, LOCAL first: current load and `served`
        counter."""
        eligible, queues = self._snapshot()
        with self._lock:
            served = dict(self._served)
            inflight = dict(self._inflight)
        names = set(eligible) | set(served)
        ordered = ([LOCAL] if LOCAL in names else []) + sorted(name for name in names if name != LOCAL)
        return [
            {
                "name": name,
                "queue": inflight.get(name, 0) + eligible.get(name, queues.get(name, 0)),
                "served": served.get(name, 0),
            }
            for name in ordered
        ]

    def forget(self, target: str) -> None:
        """Remove affinities that point to `target`."""
        with self._lock:
            for session_id in [key for key, (name, _) in self._affinity.items() if name == target]:
                del self._affinity[session_id]


def session_of(body: dict | None, headers: Any) -> str | None:
    """Session identifier: `body["session_id"]` if it is a non-empty string, otherwise `X-Session-Id`."""
    if isinstance(body, dict):
        value = body.get("session_id")
        if isinstance(value, str) and value.strip():
            return value.strip()
    if headers is not None:
        value = headers.get("X-Session-Id")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def relay(
    peer: dict,
    secret: str,
    path: str,
    raw_body: bytes,
    headers_in: Any,
    write_head: Callable[[int, list[tuple[str, str]]], None],
    write_chunk: Callable[[bytes], None],
    timeout_s: float,
) -> str:
    """Relays an inference request to `peer`, on signed `POST /cluster<path>`. Returns the outcome:

    - "retry": failure before the first response byte (connection, timeout, 502/503/504 status). Nothing was
      written to the client;
    - "done": response fully copied (any other status, 4xx and 500 included, no replay);
    - "client_gone": the client left during the copy; the connection to the replica is closed immediately;
    - "broken": the replica cut off after the first byte; no replay.

    `write_head` is called once, at the first byte; `write_chunk` for each block, without waiting for it to
    be full. `timeout_s`: read timeout (waiting for the first byte, then between two blocks).
    """
    full = MIRROR_PREFIX + path
    timestamp = int(time.time())
    headers = {
        "Content-Type": headers_in.get("Content-Type") or "application/json",
        "X-One-Timestamp": str(timestamp),
        "X-One-Signature": sign(secret, "POST", full, raw_body, timestamp),
        "Connection": "close",
    }
    conn = http.client.HTTPConnection(ipv4_host(peer["host"]), peer["port"], timeout=CONNECT_TIMEOUT_S)
    try:
        try:
            conn.connect()
            conn.sock.settimeout(timeout_s)
            conn.request("POST", full, body=raw_body, headers=headers)
            resp = conn.getresponse()
        except (OSError, http.client.HTTPException):
            return "retry"
        if resp.status in RETRY_STATUSES:
            return "retry"
        copied = [(name, resp.getheader(name)) for name in RELAYED_HEADERS]
        copied = [(name, value) for name, value in copied if value is not None]
        try:
            write_head(resp.status, [*copied, ("Connection", "close")])
        except OSError:
            return "client_gone"
        while True:
            try:
                block = resp.read1(COPY_BLOCK)
            except (OSError, http.client.HTTPException):
                return "broken"
            if not block:
                return "done"
            try:
                write_chunk(block)
            except OSError:
                return "client_gone"
    finally:
        conn.close()
