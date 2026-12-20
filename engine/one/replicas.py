"""Registre des replicas de la grappe, tenu a jour par sondage (cote master).

Un pair Bonjour est un replica de notre grappe si son TXT `cluster` porte l'empreinte du secret courant et
son TXT `role` vaut `replica`. Chaque tour interroge ces pairs en parallele (`GET /cluster/state`, signe).
Un replica n'apparait dans la liste qu'apres une reponse, ou apres `UNREACHABLE_AFTER` echecs consecutifs
(il est alors `unreachable`, avec le dernier etat connu).

`Fleet` pousse ensuite le modele charge sur le master vers chaque replica (synchronisation puis chargement),
une sequence par replica, dans son propre thread. La phase de chaque replica vit dans son entree du registre.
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

# Echecs consecutifs avant qu'un replica passe `unreachable`.
UNREACHABLE_AFTER = 3
# Champs de l'etat recopies depuis `/cluster/state`.
STATE_FIELDS = ("runner", "model", "batch", "queue", "slots", "tps", "free_disk_bytes", "ram_bytes", "tokens")
# Attente maximale de `stop()`. Une passe deja en cours finit en arriere-plan (thread daemon).
STOP_WAIT_S = 0.9
POLL_THREAD_NAME = "replica-poll"
# Phases d'un replica vu du master (`Fleet`).
PHASES = ("idle", "syncing", "loading", "ready", "error")
# Etats du runner d'un replica pour lesquels un modele est charge.
LOADED_RUNNERS = ("ready", "busy")
# Echecs reseau consecutifs de la synchronisation ou du chargement avant `error` (`unreachable`).
SYNC_FAILURES_MAX = 3
# Erreurs passageres d'une sequence, relancee quand le replica repond de nouveau : transport (master ->
# replica, replica -> master) et `busy`, le 409 d'un replica qui charge ou synchronise deja (son propre
# chargement automatique au redemarrage, par exemple). Toute autre erreur est definitive.
TRANSIENT_ERRORS = ("unreachable", "sync_failed", "busy")
# Attente avant de relancer une sequence en erreur passagere : doublee a chaque echec de suite, plafonnee.
RETRY_BASE_S = 5.0
RETRY_MAX_S = 60.0
FLEET_THREAD_PREFIX = "fleet-"

# (pair, secret) -> etat du replica. Leve une exception en cas d'echec.
PeerFetch = Callable[[dict, str], dict]


class PeerUnreachable(OSError):
    """Le replica ne repond pas, ou pas avec un objet JSON. Un echec reseau, rien de plus."""


def fetch_state(peer: dict, secret: str, timeout_s: float) -> dict:
    """`GET /cluster/state` signe, sur le pair. Leve une exception si le pair ne repond pas correctement."""
    url = f"http://{discovery.ipv4_host(peer['host'])}:{peer['port']}/cluster/state"
    with urllib.request.urlopen(signed_request(secret, "GET", url), timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("réponse de /cluster/state : objet JSON attendu")
    return obj


def http_call(
    secret: str, peer: dict, method: str, path: str, body: dict | None, timeout_s: float
) -> tuple[int, dict]:
    """Requete signee vers un replica. Rend (statut, corps JSON) pour toute reponse HTTP, erreur comprise.

    Leve `PeerUnreachable` si le replica ne repond pas ou si sa reponse n'est pas un objet JSON.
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
        raise PeerUnreachable("réponse : objet JSON attendu")
    return status, obj


@dataclass
class _Entry:
    name: str
    host: str
    port: int
    status: str = "pending"  # pending (jamais joint, pas encore en echec), ok, unreachable
    failures: int = 0
    state: dict[str, Any] = field(default_factory=lambda: dict.fromkeys(STATE_FIELDS))
    # Phase vue par `Fleet` : voir PHASES. Les octets ne valent quelque chose que pendant `syncing`.
    phase: str = "idle"
    bytes_done: int = 0
    bytes_total: int = 0
    error: str | None = None  # erreur de phase (`Fleet`) : ne sert pas aux sondages
    # Texte de la derniere sonde ratee (`_ask`), None quand le replica a repondu. Distinct de `error`.
    probe_error: str | None = None
    # Horloge monotone : debut du sondage qui a donne `state`, et pose de `phase`. Un etat sonde avant
    # la pose de la phase ne dit rien sur elle (voir `state_is_fresh`).
    state_at: float = 0.0
    phase_at: float = 0.0


class Registry:
    """Replicas de la grappe et leur etat. Sur entre threads ; `poll_once` sert aussi aux tests."""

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
        # Appele en fin de chaque tour, hors du verrou du registre (le sondage d'un tour est fini).
        self._on_round = on_round
        self._lock = threading.Lock()
        # Un seul tour a la fois : `poll_once` appele a la main pendant que la boucle tourne reste coherent.
        self._poll_lock = threading.Lock()
        self._entries: dict[str, _Entry] = {}
        self._thread: threading.Thread | None = None
        self._stop_event: threading.Event | None = None

    # --- sondage ----------------------------------------------------------------------------------

    def poll_once(self) -> None:
        """Un tour : interroge les replicas de la grappe et met le registre a jour. Leve si `peers()` leve."""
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
        """Pairs Bonjour de notre grappe dont le TXT annonce le role `replica`."""
        tag = discovery.cluster_tag(secret)
        found = []
        for peer in self._peers():
            txt = peer.get("txt") or {}
            if tag and txt.get("cluster") == tag and txt.get("role") == "replica":
                found.append(peer)
        return found

    def _sync_entries(self, replicas: list[dict]) -> None:
        """Retire les replicas qui ne sont plus de la grappe, cree ou met a jour les autres. Sous `_lock`."""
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
        """Interroge chaque replica dans son thread. Attente bornee a `timeout_s` au total : un pair muet
        est compte en echec sans retarder les autres. Rend les reponses recues, par nom, et le texte de
        l'echec de chaque sonde ratee, par nom (un pair muet au-dela du delai a un texte de delai)."""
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
            name: box.get("error", f"pas de reponse en {self.timeout_s:g} s")
            for name, box in boxes.items()
            if name not in answers
        }
        return answers, errors

    def _ask(self, peer: dict, secret: str, box: dict) -> None:
        try:
            answer = self._fetch(peer, secret)
        except Exception as err:  # pair injoignable ou reponse illisible : un echec, son texte est garde
            box["error"] = _short_error(err)
            return
        if isinstance(answer, dict):
            box["answer"] = answer
        else:
            box["error"] = "reponse non JSON objet"

    def _record(self, entry: _Entry, answer: dict | None, started: float = 0.0, error: str = "") -> None:
        """Applique le resultat d'un tour a un replica. Sous `_lock`."""
        if answer is None:
            entry.failures += 1
            entry.probe_error = error or "pas de reponse"
            if entry.failures >= UNREACHABLE_AFTER:
                entry.status = "unreachable"
            return
        entry.failures = 0
        entry.probe_error = None
        entry.status = "ok"
        entry.state = {key: answer.get(key) for key in STATE_FIELDS}
        entry.state_at = started

    # --- boucle de sondage ---------------------------------------------------------------------------

    def start(self) -> None:
        """Lance la boucle de sondage en thread daemon. Sans effet si elle tourne deja."""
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
            except Exception:  # un tour rate ne tue pas la boucle : le suivant reessaie
                pass
            stop.wait(self.interval_s)

    def stop(self) -> None:
        """Arrete la boucle. Rend la main en moins d'une seconde, meme si une passe est en cours."""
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
        """Vide le registre (le sondage, lui, ne change pas)."""
        with self._lock:
            self._entries.clear()

    def state_is_fresh(self, name: str) -> bool:
        """Vrai si l'etat sonde du replica a ete demande APRES la pose de sa phase courante."""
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
        """Pose la phase d'un replica. `error` vaut None sauf si donne ; octets gardes sauf si donnes.
        Passer en `idle` remet les octets a zero. Sans effet si le replica n'est plus au registre."""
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

    # --- lecture -------------------------------------------------------------------------------------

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
        """Replicas visibles (joints ou `unreachable`), triés par nom. Copies."""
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


# --- orchestration : synchronisation et chargement des replicas (cote master) ---------------------------


class _Cancelled(Exception):
    """La sequence a ete annulee : elle s'arrete sans rien ecrire dans la phase."""


class _Ended(Exception):
    """La sequence s'est terminee sur une erreur deja ecrite dans la phase."""


@dataclass
class _Job:
    name: str
    model_id: str
    batch: bool = False
    cancel: threading.Event = field(default_factory=threading.Event)
    thread: threading.Thread | None = None


def _short_error(err: BaseException) -> str:
    """Texte court d'une exception de sonde : son message, sans trace."""
    reason = getattr(err, "reason", None)  # urllib.error.URLError : la cause reseau est dans `reason`
    text = str(reason if reason is not None else err).strip()
    return text or type(err).__name__


def _ok(status: int) -> bool:
    return 200 <= status < 300


def _error_type(status: int, obj: dict) -> str:
    """Type d'erreur rendu par le replica (`{"error": {"type": ...}}`), sinon le statut HTTP."""
    err = obj.get("error")
    kind = err.get("type") if isinstance(err, dict) else None
    return kind if isinstance(kind, str) and kind else f"http_{status}"


def _count(value: Any, default: int) -> int:
    return value if type(value) is int else default


def _shows(view: dict, model_id: str, batch: bool = False) -> bool:
    """Vrai si l'etat montre `model_id` charge dans le mode lot voulu (`batch` absent de l'etat : faux)."""
    return (
        view.get("runner") in LOADED_RUNNERS
        and view.get("model") == model_id
        and bool(view.get("batch")) == batch
    )


class Fleet:
    """Pousse le modele charge sur le master vers chaque replica `ok` : synchronisation, puis chargement.

    Une sequence par replica, dans un thread `fleet-<nom>`. Une nouvelle demande pour un replica annule la
    sequence en cours (elle finit avant que la suivante ne parle au replica). Les replicas sont independants.
    Le transport `call(peer, method, path, body) -> (statut, JSON)` est injectable ; il leve `OSError` si le
    replica ne repond pas. Par defaut, requetes signees avec le secret de grappe.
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
        # Relances des erreurs passageres : nom -> (echecs de suite, heure de la prochaine relance).
        self._retries: dict[str, tuple[int, float | None]] = {}
        self._secret = secret
        self._master_port = master_port
        self._call = call or self._signed_call
        self.sync_poll_s = sync_poll_s
        self.load_timeout_s = load_timeout_s
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._jobs: dict[str, _Job] = {}
        # Modele voulu par le master sur ses replicas : (id, taille, mode lot), ou None si rien n'est voulu.
        self._wanted: tuple[str, int, bool] | None = None

    def _signed_call(self, peer: dict, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        secret = self._secret()
        if not secret:
            raise PeerUnreachable("aucun secret de grappe")
        return http_call(secret, peer, method, path, body, self.timeout_s)

    # --- ordres du master ----------------------------------------------------------------------------

    def propagate(self, model_id: str, total_bytes: int, batch: bool = False) -> None:
        """Le master a charge `model_id` (`total_bytes` octets, mode lot `batch`) : sequence pour chaque
        replica `ok`."""
        with self._lock:
            self._wanted = (model_id, total_bytes, batch)
            self._retries.clear()
            for view in self._registry.list():
                if view["status"] == "ok":
                    self._start_locked(view, model_id, total_bytes, batch)

    def refuse(self, reason: str) -> None:
        """Modele non servable : rien n'est voulu, chaque replica `ok` passe en erreur."""
        with self._lock:
            self._wanted = None
            self._retries.clear()
            jobs = self._cancel_all_locked()
            for view in self._registry.list():
                if view["status"] == "ok":
                    self._registry.set_phase(view["name"], "error", error=reason)
        self._join(jobs)

    def unload_all(self) -> None:
        """Le master decharge : annule les sequences, phases a `idle`, decharge chaque replica `ok`."""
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
        """Un echec de dechargement d'un replica n'a pas d'effet sur le master ni sur les autres."""
        try:
            self._call(view, "POST", "/cluster/unload", {})
        except Exception:
            pass

    def stop(self) -> None:
        """Annule toutes les sequences, attend leurs threads, et oublie le modele voulu."""
        with self._lock:
            self._wanted = None
            self._retries.clear()
            jobs = self._cancel_all_locked()
            for job in jobs:
                self._registry.set_phase(job.name, "idle")
        self._join(jobs)

    def reconcile(self) -> None:
        """A chaque tour du registre : lance la sequence des replicas `ok` en `idle` (apparus, ou remis en
        `idle`) ; repasse en `idle` un replica `ready` qui ne montre plus le modele voulu dans le mode lot
        voulu. Une erreur passagere (`TRANSIENT_ERRORS`) est relancee apres une attente croissante, une fois
        que le replica a repondu a un sondage ; toute autre erreur est definitive."""
        with self._lock:
            if self._wanted is None:
                return
            model_id, total, batch = self._wanted
            for view in self._registry.list():
                name, phase = view["name"], view["phase"]
                if view["status"] != "ok" or name in self._jobs:
                    continue
                if phase in ("syncing", "loading"):
                    # Sequence absente sans phase finale (arret interrompu) : repartira au tour suivant.
                    self._registry.set_phase(name, "idle")
                elif phase == "ready" and not _shows(view, model_id, batch):
                    # Un sondage parti avant le passage a `ready` montre encore l'ancien etat : on attend
                    # un etat demande apres, sinon le replica serait recharge pour rien.
                    if self._registry.state_is_fresh(name):
                        self._registry.set_phase(name, "idle")
                elif phase == "error" and view["error"] in TRANSIENT_ERRORS:
                    self._retry_locked(name)
                elif phase == "idle":
                    self._start_locked(view, model_id, total, batch)
                if phase == "ready":
                    self._retries.pop(name, None)

    def _retry_locked(self, name: str) -> None:
        """Replica `ok` en erreur passagere : arme l'attente au premier passage, puis le remet en `idle`
        quand elle est ecoulee et qu'il a repondu a un sondage depuis l'echec. Sous `_lock`."""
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
        """Lance la sequence d'un replica, en annulant celle qui tourne. Sous `_lock`."""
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
        """Annule et oublie toutes les sequences ; rend les jobs a attendre hors du verrou. Sous `_lock`."""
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
            # La sequence precedente, annulee, finit avant que celle-ci ne parle au replica.
            if previous is not None and previous.thread is not None:
                previous.thread.join(self.timeout_s + 1.0)
            self._sequence(job, peer, total)
        except (_Cancelled, _Ended):
            pass
        except Exception:  # bug local : ce replica passe en erreur, la flotte continue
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
        # Garde-fou RAM : un modele qui ne tient pas dans ce replica n'est pas envoye.
        ram = peer.get("ram_bytes")
        if ram is not None and not models.fits(total, ram):
            self._fail(job, "model_too_large")
        # 1. Synchronisation : le replica tire le modele du master.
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
            # `verifying` (hachage des fichiers presents) et `running` : en cours, la phase reste `syncing`.
            if state in ("error", "cancelled"):
                self._fail(job, str(obj.get("error") or state))
        # 2. Chargement : le replica charge le modele qu'il vient de recevoir.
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
                self._fail(job, str(obj.get("error") or "erreur du runner"))
            if _shows(obj, model_id, job.batch):
                self._mark(job, "ready")
                return

    def _ask(
        self, job: _Job, peer: dict, method: str, path: str, body: dict | None = None
    ) -> tuple[int | None, dict]:
        """Une requete au replica. Leve `_Cancelled` si annulee ; un replica muet rend (None, {})."""
        if job.cancel.is_set():
            raise _Cancelled()
        try:
            return self._call(peer, method, path, body)
        except OSError:
            return None, {}

    def _pause(self, job: _Job) -> None:
        """Attente entre deux tours de sondage. Reveillee par l'annulation."""
        if job.cancel.wait(self.sync_poll_s):
            raise _Cancelled()

    def _mark(self, job: _Job, phase: str, **fields: Any) -> None:
        """Pose la phase du replica, sauf si la sequence a ete annulee entre-temps."""
        with self._lock:
            if job.cancel.is_set():
                raise _Cancelled()
            self._registry.set_phase(job.name, phase, **fields)

    def _fail(self, job: _Job, error: str) -> None:
        self._mark(job, "error", error=error)
        raise _Ended()
