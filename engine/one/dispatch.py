"""Repartition de l'inference entre le runner du master et les replicas prets (master en mode replica).

Le master choisit une cible (`LOCAL` ou un replica), puis relaie la requete telle quelle vers le replica, sur
la route miroir signee `/cluster<chemin>`. La reponse est recopiee au client sans mise en tampon. Aucune
logique d'inference ici : le replica traite la route miroir avec les memes fonctions que la route publique.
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

# Nom de la cible « runner du master ».
LOCAL = "local"
# Sessions gardees pour l'affinite : au-dela, la plus ancienne est evincee.
MAX_SESSIONS = 10_000
# Delai de connexion au replica. Le delai de lecture (`timeout_s` de `relay`) couvre le reste.
CONNECT_TIMEOUT_S = 5.0
# Taille maximale d'un bloc lu puis recopie : un flux SSE n'attend pas qu'un bloc soit plein.
COPY_BLOCK = 64 * 1024
# Statuts du replica qui signifient « pas servi » : la requete est rejouee ailleurs, rien n'est ecrit.
RETRY_STATUSES = (502, 503, 504)
# En-tetes de la reponse du replica recopies au client (Connection: close est toujours ajoute).
RELAYED_HEADERS = ("Content-Type", "Content-Length", "Cache-Control")
# Prefixe des routes miroir signees.
MIRROR_PREFIX = "/cluster"


def _count(value: Any) -> int:
    """Un compteur venant d'un sondage : entier, sinon 0."""
    return value if type(value) is int else 0


class Dispatcher:
    """Choisit la cible de chaque requete. Sur entre threads.

    `replicas()` rend les elements de `Registry.list()`. `local_ready()` dit si le runner du master sert, et
    `local_slots()` combien de requetes il mene de front. `now` est l'horloge monotone (injectable pour les
    tests) ; l'affinite expire `affinity_ttl_s` apres la derniere requete d'une session.

    Affinite : une session garde sa cible tant que celle-ci a une place libre (charge < places). Pleine,
    la requete va a la cible la moins chargee et la session s'y attache : une requete n'attend jamais
    derriere une longue generation pendant qu'une autre cible est libre.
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
        # Requetes en cours confiees par ce dispatcher, par cible.
        self._inflight: dict[str, int] = {}
        # Requetes servies avec succes, par cible.
        self._served: dict[str, int] = {}
        # session -> (cible, expiration). Ordre : du plus ancien usage au plus recent.
        self._affinity: OrderedDict[str, tuple[str, float]] = OrderedDict()

    # --- lecture de l'etat des cibles ---------------------------------------------------------------

    def _slots(self) -> dict[str, int]:
        """Places de chaque cible : celles du runner du master, celles annoncees par chaque replica (1 si
        le replica n'en annonce pas)."""
        slots = {LOCAL: max(1, _count(self._local_slots()))}
        for view in self._replicas():
            slots[view["name"]] = max(1, _count(view.get("slots")))
        return slots

    def _snapshot(self) -> tuple[dict[str, int], dict[str, int]]:
        """(cibles eligibles -> queue sondee, queue sondee de chaque replica connu).

        LOCAL n'a pas de queue sondee : sa charge est celle que ce dispatcher lui a confiee.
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

    # --- choix ---------------------------------------------------------------------------------------

    def _purge_locked(self, now: float) -> None:
        """Retire les affinites expirees, puis evince les plus anciennes au-dela de `MAX_SESSIONS`."""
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
        """Choisit la cible parmi `bases` (cible -> queue sondee), `slots` donnant les places de chacune.
        Sous `_lock`."""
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
        """Cible d'une requete, sans rien compter. `None` si aucune cible n'est eligible."""
        bases, _ = self._snapshot()
        slots = self._slots()
        with self._lock:
            return self._choose_locked(bases, slots, session_id, exclude, self._now())

    def claim(self, session_id: str | None, exclude: frozenset[str] = frozenset()) -> str | None:
        """`pick` et `begin` en un seul geste, sous le verrou : deux requetes simultanees ne tombent pas
        sur la meme cible avant que la charge de la premiere ne soit comptee. A terminer par `end`."""
        bases, _ = self._snapshot()
        slots = self._slots()
        with self._lock:
            target = self._choose_locked(bases, slots, session_id, exclude, self._now())
            if target is not None:
                self._inflight[target] = self._inflight.get(target, 0) + 1
            return target

    # --- comptage ------------------------------------------------------------------------------------

    def begin(self, target: str) -> None:
        with self._lock:
            self._inflight[target] = self._inflight.get(target, 0) + 1

    def end(self, target: str, ok: bool) -> None:
        """Fin d'une requete confiee a `target`. `ok` compte une requete servie."""
        with self._lock:
            left = self._inflight.get(target, 0) - 1
            if left > 0:
                self._inflight[target] = left
            else:
                self._inflight.pop(target, None)
            if ok:
                self._served[target] = self._served.get(target, 0) + 1

    def targets(self) -> list[dict]:
        """Cibles eligibles ou ayant deja servi, LOCAL en premier : charge courante et compteur `served`."""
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
        """Retire les affinites qui pointent vers `target`."""
        with self._lock:
            for session_id in [key for key, (name, _) in self._affinity.items() if name == target]:
                del self._affinity[session_id]


def session_of(body: dict | None, headers: Any) -> str | None:
    """Identifiant de session : `body["session_id"]` s'il est une chaine non vide, sinon `X-Session-Id`."""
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
    """Relaie une requete d'inference vers `peer`, sur `POST /cluster<path>` signe. Rend l'issue :

    - "retry" : echec avant le premier octet de reponse (connexion, delai, statut 502/503/504). Rien n'a
      ete ecrit au client ;
    - "done" : reponse entierement recopiee (tout autre statut, 4xx et 500 compris, sans rejeu) ;
    - "client_gone" : le client est parti pendant la recopie ; la connexion au replica est fermee aussitot ;
    - "broken" : le replica a coupe apres le premier octet ; pas de rejeu.

    `write_head` est appele une fois, au premier octet ; `write_chunk` pour chaque bloc, sans attendre qu'il
    soit plein. `timeout_s` : delai de lecture (attente du premier octet, puis entre deux blocs).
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
