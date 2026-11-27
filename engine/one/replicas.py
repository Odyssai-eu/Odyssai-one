"""Registre des replicas de la grappe, tenu a jour par sondage (cote master).

Un pair Bonjour est un replica de notre grappe si son TXT `cluster` porte l'empreinte du secret courant et
son TXT `role` vaut `replica`. Chaque tour interroge ces pairs en parallele (`GET /cluster/state`, signe).
Un replica n'apparait dans la liste qu'apres une reponse, ou apres `UNREACHABLE_AFTER` echecs consecutifs
(il est alors `unreachable`, avec le dernier etat connu).
"""

from __future__ import annotations

import json
import threading
import time
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from one import discovery
from one.cluster_auth import signed_request

# Echecs consecutifs avant qu'un replica passe `unreachable`.
UNREACHABLE_AFTER = 3
# Champs de l'etat recopies depuis `/cluster/state`.
STATE_FIELDS = ("runner", "model", "queue", "tps", "free_disk_bytes", "ram_bytes")
# Attente maximale de `stop()`. Une passe deja en cours finit en arriere-plan (thread daemon).
STOP_WAIT_S = 0.9
POLL_THREAD_NAME = "replica-poll"

# (pair, secret) -> etat du replica. Leve une exception en cas d'echec.
PeerFetch = Callable[[dict, str], dict]


def fetch_state(peer: dict, secret: str, timeout_s: float) -> dict:
    """`GET /cluster/state` signe, sur le pair. Leve une exception si le pair ne repond pas correctement."""
    url = f"http://{peer['host']}:{peer['port']}/cluster/state"
    with urllib.request.urlopen(signed_request(secret, "GET", url), timeout=timeout_s) as resp:
        obj = json.loads(resp.read().decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("réponse de /cluster/state : objet JSON attendu")
    return obj


@dataclass
class _Entry:
    name: str
    host: str
    port: int
    status: str = "pending"  # pending (jamais joint, pas encore en echec), ok, unreachable
    failures: int = 0
    state: dict[str, Any] = field(default_factory=lambda: dict.fromkeys(STATE_FIELDS))


class Registry:
    """Replicas de la grappe et leur etat. Sur entre threads ; `poll_once` sert aussi aux tests."""

    def __init__(
        self,
        peers: Callable[[], list[dict]],
        secret: Callable[[], str | None],
        interval_s: float = 5.0,
        timeout_s: float = 3.0,
        fetch: PeerFetch | None = None,
    ):
        self._peers = peers
        self._secret = secret
        self.interval_s = interval_s
        self.timeout_s = timeout_s
        self._fetch: PeerFetch = fetch or (lambda peer, key: fetch_state(peer, key, timeout_s))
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
            answers = self._query_all(replicas, secret) if replicas else {}
            with self._lock:
                for peer in replicas:
                    entry = self._entries.get(peer["name"])
                    if entry is not None:
                        self._record(entry, answers.get(peer["name"]))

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

    def _query_all(self, replicas: list[dict], secret: str) -> dict[str, dict]:
        """Interroge chaque replica dans son thread. Attente bornee a `timeout_s` au total : un pair muet
        est compte en echec sans retarder les autres. Rend les reponses recues, par nom."""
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
        return {name: box["answer"] for name, box in boxes.items() if "answer" in box}

    def _ask(self, peer: dict, secret: str, box: dict) -> None:
        try:
            answer = self._fetch(peer, secret)
        except Exception:  # pair injoignable ou reponse illisible : un echec, rien de plus
            return
        if isinstance(answer, dict):
            box["answer"] = answer

    def _record(self, entry: _Entry, answer: dict | None) -> None:
        """Applique le resultat d'un tour a un replica. Sous `_lock`."""
        if answer is None:
            entry.failures += 1
            if entry.failures >= UNREACHABLE_AFTER:
                entry.status = "unreachable"
            return
        entry.failures = 0
        entry.status = "ok"
        entry.state = {key: answer.get(key) for key in STATE_FIELDS}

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

    # --- lecture -------------------------------------------------------------------------------------

    @staticmethod
    def _view(entry: _Entry) -> dict:
        return {
            "name": entry.name,
            "host": entry.host,
            "port": entry.port,
            "status": entry.status,
            **{key: entry.state.get(key) for key in STATE_FIELDS},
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
