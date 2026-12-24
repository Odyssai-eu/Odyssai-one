"""Registry of cluster replicas, kept up to date by polling (master side).

A Bonjour peer is a replica of our cluster if its TXT `cluster` carries the fingerprint of the current secret
and
its TXT `role` equals `replica`. Each round queries these peers in parallel (`GET /cluster/state`, signed).
A replica only appears in the list after a response, or after `UNREACHABLE_AFTER` consecutive failures
(it is then `unreachable`, with the last known state).

`Fleet` then pushes the model loaded on the master to each replica (sync then load),
one sequence per replica, in its own thread. Each replica's phase lives in its registry entry.
"""

from __future__ import annotations

import http.client
import json
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from one import discovery, models
from one.cluster_auth import signed_request

# Consecutive failures before a replica becomes `unreachable`.
UNREACHABLE_AFTER = 3
# State fields copied from `/cluster/state`.
STATE_FIELDS = ("runner", "model", "batch", "queue", "slots", "tps", "free_disk_bytes", "ram_bytes", "tokens")
# Maximum wait for `stop()`. A pass already in progress finishes in the background (daemon thread).
STOP_WAIT_S = 0.9
POLL_THREAD_NAME = "replica-poll"
# Phases of a replica as seen from the master (`Fleet`).
PHASES = ("idle", "syncing", "loading", "ready", "error")
# Runner states of a replica for which a model is loaded.
LOADED_RUNNERS = ("ready", "busy")
# Consecutive network failures of sync or load before `error` (`unreachable`).
SYNC_FAILURES_MAX = 3
# Transient errors of a sequence, retried when the replica responds again: transport (master ->
# replica, replica -> master) and `busy`, the 409 of a replica that is already loading or syncing (its own
# automatic load on restart, for example). Any other error is final.
TRANSIENT_ERRORS = ("unreachable", "sync_failed", "busy")
# Wait before retrying a sequence in transient error: doubled on each consecutive failure, capped.
RETRY_BASE_S = 5.0
RETRY_MAX_S = 60.0
FLEET_THREAD_PREFIX = "fleet-"

# (peer, secret) -> replica state. Raises an exception on failure.
PeerFetch = Callable[[dict, str], dict]


class PeerUnreachable(OSError):
    """The replica does not respond, or not with a JSON object. A network failure, nothing more."""


def fetch_state(peer: dict, secret: str, timeout_s: float) -> dict:
    """Signed `GET /cluster/state` on the peer. Raises an exception if the peer does not respond properly."""
    url = f"http://{discovery.ipv4_host(peer['host'])}:{peer['port']}/cluster/state"
    with urllib.request.urlopen(signed_request(secret, "GET", url), timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("response from /cluster/state: JSON object expected")
    return obj


def http_call(
    secret: str, peer: dict, method: str, path: str, body: dict | None, timeout_s: float
) -> tuple[int, dict]:
    """Signed request to a replica. Returns (status, JSON body) for any HTTP response, errors included.

    Raises `PeerUnreachable` if the replica does not respond or if its response is not a JSON object.
    """
    url = f"http://{discovery.ipv4_host(peer['host'])}:{peer['port']}{path}"
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = signed_request(secret, method, url, data)
    try:
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as resp:
                status, raw = resp.status, resp.read()
        except urllib.error.HTTPError as err:
            status, raw = err.code, err.read()
        obj = json.loads(raw.decode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError) as err:
        raise PeerUnreachable(str(err)) from None
    if not isinstance(obj, dict):
        raise PeerUnreachable("response: JSON object expected")
    return status, obj


@dataclass
class _Entry:
    name: str
    host: str
    port: int
    status: str = "pending"  # pending (never reached, not yet failed), ok, unreachable
    failures: int = 0
    state: dict[str, Any] = field(default_factory=lambda: dict.fromkeys(STATE_FIELDS))
    # Phase vue par `Fleet` : voir PHASES. Les octets ne valent quelque chose que pendant `syncing`.
    phase: str = "idle"
    bytes_done: int = 0
    bytes_total: int = 0
    error: str | None = None  # phase error (`Fleet`): not used for probes
    # Text of the last failed probe (`_ask`), None when the replica answered. Distinct from `error`.
    probe_error: str | None = None
    # Monotonic clock: start of the probe that produced `state`, and when `phase` was set. A state probed
    # before the phase was set says nothing about it (see `state_is_fresh`).
    state_at: float = 0.0
    phase_at: float = 0.0


class Registry:
    """Cluster replicas and their state. Thread-safe; `poll_once` is also used by tests."""

    def __init__(
        self,
        peers: Callable[[], list[dict]],
        secret: Callable[[], str | None],
        interval_s: float = 5.0,
        timeout_s: float = 3.0,
        fetch: PeerFetch | None = None,
        on_round: Callable[[], None] | None = None,
    ):
        self._peers = peers
        self._secret = secret
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self._fetch: PeerFetch = fetch or (lambda peer, key: fetch_state(peer, key, timeout_s))
        # Called at the end of each round, outside the registry lock (the round's probing is done).
        self._on_round = on_round
        self._lock = threading.Lock()
        # One round at a time: `poll_once` called by hand while the loop runs stays consistent.
        self._poll_lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None

    # --- probing ----------------------------------------------------------------------------------

    def poll_once(self) -> None:
        """One round: queries the cluster replicas and updates the registry. Raises if `peers()` raises."""
        with self._poll_lock:
            secret = self._secret()
            replicas = self._cluster_replicas(secret) if secret else []
            with self._lock:
                self._sync_entries(replicas)
            started = time.monotonic()
            answers, errors = self._query_all(replicas, secret) if replicas else ({}, {})
            with self._lock:
                for peer in replicas:
                    entry = self._entries.get(peer["name"])
                    if entry is not None:
                        name = peer["name"]
                        self._record(entry, answers.get(name), started, errors.get(name, ""))
            if self._on_round is not None:
                self._on_round()

    def _cluster_replicas(self, secret: str) -> list[dict]:
        """Bonjour peers of our cluster whose TXT announces the `replica` role."""
        tag = discovery.cluster_tag(secret)
        found = []
        for peer in self._peers():
            txt = peer.get("txt") or {}
            if tag and txt.get("cluster") == tag and txt.get("role") == "replica":
                found.append(peer)
        return found

    def _sync_entries(self, replicas: list[dict]) -> None:
        """Removes replicas no longer in the cluster, creates or updates the others. Under `_lock`."""
        names = {peer["name"] for peer in replicas}
        for name in [name for name in self._entries if name not in names]:
            del self._entries[name]
        for peer in replicas:
            entry = self._entries.get(peer["name"])
            if entry is None:
                entry = _Entry(peer["name"], peer["host"], peer["port"])
                self._entries[peer["name"]] = entry
            entry.host, entry.port = peer["host"], peer["port"]

    def _query_all(self, replicas: list[dict], secret: str) -> tuple[dict[str, dict], dict[str, str]]:
        """Queries each replica in its own thread. Wait bounded to `timeout_s` in total: a silent peer
        is counted as failed without delaying the others. Returns the answers received, by name, and the
        failure text of each failed probe, by name (a peer silent past the deadline gets a timeout text)."""
        boxes: dict[str, dict] = {}
        threads = []
        for peer in replicas:
            box: dict = {}
            boxes[peer["name"]] = box
            thread = threading.Thread(target=self._ask, args=(peer, secret, box), daemon=True)
            thread.start()
            threads.append(thread)
        deadline = time.monotonic() + self.timeout_s
        for thread in threads:
            thread.join(max(0.0, deadline - time.monotonic()))
        answers = {name: box["answer"] for name, box in boxes.items() if "answer" in box}
        errors = {
            name: box.get("error", f"no response in {self.timeout_s:g} s")
            for name, box in boxes.items()
            if name not in answers
        }
        return answers, errors

    def _ask(self, peer: dict, secret: str, box: dict) -> None:
        try:
            answer = self._fetch(peer, secret)
        except Exception as err:  # peer unreachable or unreadable response: one failure, its text is kept
            box["error"] = _short_error(err)
            return
        if isinstance(answer, dict):
            box["answer"] = answer
        else:
            box["error"] = "non-JSON object response"

    def _record(self, entry: _Entry, answer: dict | None, started: float = 0.0, error: str = "") -> None:
        """Applies the result of a round to a replica. Under `_lock`."""
        if answer is None:
            entry.failures += 1
            entry.probe_error = error or "no response"
            if entry.failures >= UNREACHABLE_AFTER:
                entry.status = "unreachable"
            return
        entry.failures = 0
        entry.probe_error = None
        entry.status = "ok"
        entry.state = {key: answer.get(key) for key in STATE_FIELDS}
        entry.state_at = started

    # --- polling loop --------------------------------------------------------------------------------

    def start(self) -> None:
        """Starts the polling loop in a daemon thread. No effect if it is already running."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            stop = threading.Event()
            self._stop_event = stop
            self._thread = threading.Thread(
                target=self._loop, args=(stop,), name=POLL_THREAD_NAME, daemon=True
            )
            self._thread.start()

    def _loop(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.poll_once()
            except Exception:  # a missed round does not kill the loop: the next one retries
                pass
            stop.wait(self.interval_s)

    def stop(self) -> None:
        """Stops the loop. Returns in under a second, even if a pass is in progress."""
        with self._lock:
            stop, thread = self._stop_event, self._thread
            self._stop_event, self._thread = None, None
        if stop is not None:
            stop.set()
        if thread is not None and thread is not threading.current_thread():
            thread.join(STOP_WAIT_S)

    @property
    def running(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def clear(self) -> None:
        """Clears the registry (polling itself does not change)."""
        with self._lock:
            self._entries.clear()

    def state_is_fresh(self, name: str) -> bool:
        """True if the replica's polled state was requested AFTER its current phase was set."""
        with self._lock:
            entry = self._entries.get(name)
            return entry is not None and entry.state_at > entry.phase_at

    def set_phase(
        self,
        name: str,
        phase: str,
        *,
        error: str | None = None,
        bytes_done: int | None = None,
        bytes_total: int | None = None,
    ) -> None:
        """Sets a replica's phase. `error` is None unless given; bytes kept unless given.
        Switching to `idle` resets the bytes to zero. No effect if the replica is no longer in the
        registry."""
        with self._lock:
            entry = self._entries.get(name)
            if entry is None:
                return
            entry.phase = phase
            entry.phase_at = time.monotonic()
            entry.error = error
            if phase == "idle":
                entry.bytes_done = entry.bytes_total = 0
            if bytes_done is not None:
                entry.bytes_done = bytes_done
            if bytes_total is not None:
                entry.bytes_total = bytes_total

    # --- reading ------------------------------------------------------------------------------------

    @staticmethod
    def _view(entry: _Entry) -> dict:
        return {
            "name": entry.name,
            "host": entry.host,
            "port": entry.port,
            "status": entry.status,
            **{key: entry.state.get(key) for key in STATE_FIELDS},
            "phase": entry.phase,
            "bytes_done": entry.bytes_done,
            "bytes_total": entry.bytes_total,
            "error": entry.error,
            "probe_error": entry.probe_error,
        }

    def list(self) -> list[dict]:
        """Visible replicas (joined or `unreachable`), sorted by name. Copies."""
        with self._lock:
            return [
                self._view(entry)
                for entry in sorted(self._entries.values(), key=lambda entry: entry.name)
                if entry.status != "pending"
            ]

    def get(self, name: str) -> dict | None:
        with self._lock:
            entry = self._entries.get(name)
            if entry is None or entry.status == "pending":
                return None
            return self._view(entry)


# --- orchestration: synchronization and loading of replicas (master side) -------------------------------


class _Cancelled(Exception):
    """The sequence was cancelled: it stops without writing anything to the phase."""


class _Ended(Exception):
    """The sequence ended on an error already written to the phase."""


@dataclass
class _Job:
    name: str
    model_id: str
    batch: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


def _short_error(err: BaseException) -> str:
    """Short text of a probe exception: its message, without traceback."""
    reason = getattr(err, "reason", None)  # urllib.error.URLError: the network cause is in `reason`
    text = str(reason if reason is not None else err).strip()
    return text or type(err).__name__


def _ok(status: int) -> bool:
    return 200 <= status < 300


def _error_type(status: int, obj: dict) -> str:
    """Error type returned by the replica (`{"error": {"type": ...}}`), otherwise the HTTP status."""
    err = obj.get("error")
    kind = err.get("type") if isinstance(err, dict) else None
    return kind if isinstance(kind, str) and kind else f"http_{status}"


def _count(value: Any, default: int) -> int:
    return value if type(value) is int else default


def _shows(view: dict, model_id: str, batch: bool = False) -> bool:
    """True if the state shows `model_id` loaded in the desired batch mode (`batch` absent from state:
    false)."""
    return (
        view.get("runner") in LOADED_RUNNERS
        and view.get("model") == model_id
        and bool(view.get("batch")) == batch
    )


class Fleet:
    """Pushes the model loaded on the master to each `ok` replica: synchronization, then loading.

    One sequence per replica, in a `fleet-<name>` thread. A new request for a replica cancels the
    current sequence (it finishes before the next one talks to the replica). Replicas are independent.
    The transport `call(peer, method, path, body) -> (status, JSON)` is injectable; it raises `OSError` if the
    replica does not respond. By default, requests signed with the cluster secret.
    """

    def __init__(
        self,
        registry: Registry,
        secret: Callable[[], str | None],
        master_port: Callable[[], int | None],
        *,
        call: Callable[[dict, str, str, dict | None], tuple[int, dict]] | None = None,
        sync_poll_s: float = 1.0,
        load_timeout_s: float = 600.0,
        timeout_s: float = 5.0,
        clock: Callable[[], float] = time.monotonic,
    ):
        self._registry = registry
        self._clock = clock
        # Retries of transient errors: name -> (consecutive failures, time of the next retry).
        self._retries: dict[str, tuple[int, float | None]] = {}
        self._secret = secret
        self._master_port = master_port
        self._call = call or self._signed_call
        self.sync_poll_s = sync_poll_s
        self.load_timeout_s = load_timeout_s
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        # Model wanted by the master on its replicas: (id, size, batch mode), or None if nothing is wanted.
        self._wanted: tuple[str, int, bool] | None = None

    def _signed_call(self, peer: dict, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        secret = self._secret()
        if not secret:
            raise PeerUnreachable("no cluster secret")
        return http_call(secret, peer, method, path, body, self.timeout_s)

    # --- master orders -------------------------------------------------------------------------------

    def propagate(self, model_id: str, total_bytes: int, batch: bool = False) -> None:
        """The master has loaded `model_id` (`total_bytes` bytes, batch mode `batch`): sequence for each
        `ok` replica."""
        with self._lock:
            self._wanted = (model_id, total_bytes, batch)
            self._retries.clear()
            for view in self._registry.list():
                if view["status"] == "ok":
                    self._start_locked(view, model_id, total_bytes, batch)

    def refuse(self, reason: str) -> None:
        """Model not servable: nothing is wanted, each `ok` replica goes to error."""
        with self._lock:
            self._wanted = None
            self._retries.clear()
            jobs = self._cancel_all_locked()
            for view in self._registry.list():
                if view["status"] == "ok":
                    self._registry.set_phase(view["name"], "error", error=reason)
        self._join(jobs)

    def unload_all(self) -> None:
        """The master unloads: cancels the sequences, phases to `idle`, unloads each `ok` replica."""
        with self._lock:
            self._wanted = None
            self._retries.clear()
            jobs = self._cancel_all_locked()
            views = self._registry.list()
            for view in views:
                self._registry.set_phase(view["name"], "idle")
        self._join(jobs)
        threads = [
            threading.Thread(
                target=self._unload_one,
                args=(view,),
                name=f"{FLEET_THREAD_PREFIX}unload-{view['name']}",
                daemon=True,
            )
            for view in views
            if view["status"] == "ok"
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(self.timeout_s + 1.0)

    def _unload_one(self, view: dict) -> None:
        """A failure to unload a replica has no effect on the master or on the others."""
        try:
            self._call(view, "POST", "/cluster/unload", {})
        except Exception:
            pass

    def stop(self) -> None:
        """Cancels all sequences, waits for their threads, and forgets the wanted model."""
        with self._lock:
            self._wanted = None
            self._retries.clear()
            jobs = self._cancel_all_locked()
            for job in jobs:
                self._registry.set_phase(job.name, "idle")
        self._join(jobs)

    def reconcile(self) -> None:
        """On each registry round: starts the sequence of `ok` replicas in `idle` (appeared, or put back in
        `idle`); puts back in `idle` a `ready` replica that no longer shows the wanted model in the wanted
        batch mode. A transient error (`TRANSIENT_ERRORS`) is retried after a growing wait, once
        the replica has answered a probe; any other error is final."""
        with self._lock:
            if self._wanted is None:
                return
            model_id, total, batch = self._wanted
            for view in self._registry.list():
                name, phase = view["name"], view["phase"]
                if view["status"] != "ok" or name in self._jobs:
                    continue
                if phase in ("syncing", "loading"):
                    # Sequence missing without a final phase (interrupted stop): will restart on the next
                    # round.
                    self._registry.set_phase(name, "idle")
                elif phase == "ready" and not _shows(view, model_id, batch):
                    # A poll started before the switch to `ready` still shows the old state: we wait
                    # for a state requested afterwards, otherwise the replica would be reloaded for nothing.
                    if self._registry.state_is_fresh(name):
                        self._registry.set_phase(name, "idle")
                elif phase == "error" and view["error"] in TRANSIENT_ERRORS:
                    self._retry_locked(name)
                elif phase == "idle":
                    self._start_locked(view, model_id, total, batch)
                if phase == "ready":
                    self._retries.pop(name, None)

    def _retry_locked(self, name: str) -> None:
        """Replica `ok` in transient error: arms the wait on the first pass, then puts it back in `idle`
        once it has elapsed and it has answered a poll since the failure. Under `_lock`."""
        now = self._clock()
        failures, due = self._retries.get(name, (0, None))
        if due is None:
            delay = min(RETRY_MAX_S, RETRY_BASE_S * 2**failures)
            self._retries[name] = (failures, now + delay)
        elif now >= due and self._registry.state_is_fresh(name):
            self._retries[name] = (failures + 1, None)
            self._registry.set_phase(name, "idle")

    # --- sequences -----------------------------------------------------------------------------------

    def _start_locked(self, view: dict, model_id: str, total: int, batch: bool = False) -> None:
        """Starts a replica's sequence, cancelling the one currently running. Under `_lock`."""
        name = view["name"]
        previous = self._jobs.get(name)
        if previous is not None:
            previous.cancel.set()
        job = _Job(name, model_id, batch)
        self._jobs[name] = job
        job.thread = threading.Thread(
            target=self._run,
            args=(job, dict(view), total, previous),
            name=f"{FLEET_THREAD_PREFIX}{name}",
            daemon=True,
        )
        job.thread.start()

    def _cancel_all_locked(self) -> list[_Job]:
        """Cancels and forgets all sequences; returns the jobs to wait for outside the lock. Under `_lock`."""
        jobs = list(self._jobs.values())
        for job in jobs:
            job.cancel.set()
        self._jobs.clear()
        return jobs

    def _join(self, jobs: list[_Job]) -> None:
        for job in jobs:
            thread = job.thread
            if thread is not None and thread is not threading.current_thread():
                thread.join(self.timeout_s + 1.0)

    def _run(self, job: _Job, peer: dict, total: int, previous: _Job | None) -> None:
        try:
            # The previous, cancelled sequence finishes before this one talks to the replica.
            if previous is not None and previous.thread is not None:
                previous.thread.join(self.timeout_s + 1.0)
            self._sequence(job, peer, total)
        except (_Cancelled, _Ended):
            pass
        except Exception:  # local bug: this replica goes into error, the fleet continues
            try:
                self._fail(job, "erreur_interne")
            except (_Cancelled, _Ended):
                pass
        finally:
            with self._lock:
                if self._jobs.get(job.name) is job:
                    del self._jobs[job.name]

    def _sequence(self, job: _Job, peer: dict, total: int) -> None:
        model_id = job.model_id
        # RAM guard: a model that does not fit in this replica is not sent.
        ram = peer.get("ram_bytes")
        if ram is not None and not models.fits(total, ram):
            self._fail(job, "model_too_large")
        # 1. Sync: the replica pulls the model from the master.
        self._mark(job, "syncing", bytes_done=0, bytes_total=total)
        status, obj = self._ask(
            job, peer, "POST", "/cluster/sync", {"id": model_id, "port": self._master_port()}
        )
        if status is None:
            self._fail(job, "unreachable")
        if not _ok(status):
            self._fail(job, _error_type(status, obj))
        failures = 0
        while True:
            self._pause(job)
            status, obj = self._ask(job, peer, "GET", "/cluster/sync")
            if status is None or not _ok(status):
                failures += 1
                if failures >= SYNC_FAILURES_MAX:
                    self._fail(job, "unreachable")
                continue
            failures = 0
            state = obj.get("state")
            self._mark(
                job,
                "syncing",
                bytes_done=_count(obj.get("bytes_done"), 0),
                bytes_total=_count(obj.get("bytes_total"), total),
            )
            if state == "done":
                break
            # `verifying` (hashing of present files) and `running`: in progress, the phase stays `syncing`.
            if state in ("error", "cancelled"):
                self._fail(job, str(obj.get("error") or state))
        # 2. Loading: the replica loads the model it has just received.
        status, obj = self._ask(job, peer, "POST", "/cluster/load", {"id": model_id, "batch": job.batch})
        if status is None:
            self._fail(job, "unreachable")
        if not _ok(status):
            self._fail(job, _error_type(status, obj))
        self._mark(job, "loading")
        deadline = time.monotonic() + self.load_timeout_s
        failures = 0
        while True:
            if time.monotonic() >= deadline:
                self._fail(job, "load_timeout")
            self._pause(job)
            status, obj = self._ask(job, peer, "GET", "/cluster/state")
            if status is None or not _ok(status):
                failures += 1
                if failures >= SYNC_FAILURES_MAX:
                    self._fail(job, "unreachable")
                continue
            failures = 0
            if obj.get("runner") == "error":
                self._fail(job, str(obj.get("error") or "runner error"))
            if _shows(obj, model_id, job.batch):
                self._mark(job, "ready")
                return

    def _ask(
        self, job: _Job, peer: dict, method: str, path: str, body: dict | None = None
    ) -> tuple[int | None, dict]:
        """A request to the replica. Raises `_Cancelled` if cancelled; a silent replica returns (None, {})."""
        if job.cancel.is_set():
            raise _Cancelled()
        try:
            return self._call(peer, method, path, body)
        except OSError:
            return None, {}

    def _pause(self, job: _Job) -> None:
        """Wait between two polling rounds. Woken up by cancellation."""
        if job.cancel.wait(self.sync_poll_s):
            raise _Cancelled()

    def _mark(self, job: _Job, phase: str, **fields: Any) -> None:
        """Sets the replica phase, unless the sequence was cancelled in the meantime."""
        with self._lock:
            if job.cancel.is_set():
                raise _Cancelled()
            self._registry.set_phase(job.name, phase, **fields)

    def _fail(self, job: _Job, error: str) -> None:
        self._mark(job, "error", error=error)
        raise _Ended()
