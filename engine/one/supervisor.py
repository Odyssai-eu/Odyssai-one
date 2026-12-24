"""Superviseur du runner : lancement, attente de `ready`, file de generation, arret."""

from __future__ import annotations

import collections
import json
import os
import queue
import subprocess
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from pathlib import Path

from one.neutrino import NEUTRINO_SLOTS

DEFAULT_RUNNER = Path(__file__).resolve().parents[1] / "vendor" / "runner.py"
# Runner mlx-vlm : lance par l'interpreteur qui porte mlx-vlm, pour un modele qui a un drafter.
VLM_RUNNER = Path(__file__).resolve().parents[1] / "vlm" / "runner_vlm.py"
# Runner d'embeddings : meme interpreteur que le drafter (mlx-vlm), mlx-embeddings importe par lui.
EMBED_RUNNER = Path(__file__).resolve().parents[1] / "vlm" / "runner_embed.py"
# Runner Splash : meme Python que le serveur (bibliotheque standard seule), pilote `splash serve`.
SPLASH_RUNNER = Path(__file__).resolve().parent / "runner_splash.py"
# Runner Neutrino-2 : meme Python que le serveur, pilote `fermion serve neutrino-2` (une requete a la fois).
NEUTRINO_RUNNER = Path(__file__).resolve().parent / "runner_neutrino.py"
STDERR_TAIL = 20
# Delai court accorde aux fils lecteurs pour finir (EOF) avant de fermer les tubes restants.
STOP_GRACE_S = 2
# Delai accorde a un processus apres SIGKILL. Au-dela, il est bloque dans le noyau (vu le 2026-12-11 :
# runner en etat `E` apres un travail Metal qui ne se terminait pas) : on le signale, on ne l'attend pas.
KILL_WAIT_S = 10
TERMINAL_EVENTS = ("done", "error")
# Nombre de generations menees de front par le runner en mode lot (continuous batching).
BATCH_SIZE = 8
# Fenetre glissante du debit instantane (activite) : jetons generes sur les 2 dernieres secondes.
FENETRE_DEBIT_S = 2.0


class RunnerError(Exception):
    """Le runner est mort avant `ready`, ou n'a pas repondu dans le delai."""


def unkillable_message(pid: int) -> str:
    return (
        f"le processus {pid} ne meurt pas apres SIGKILL (bloque dans le noyau, "
        "souvent un travail GPU qui ne se termine pas) : redemarrer le Mac"
    )


def runner_command(
    python: str, model_path: str | Path, batch: bool = False
) -> tuple[list[str], dict[str, str]]:
    """Commande et environnement du runner reel, en single-node. `batch` : mode lot du runner."""
    env = {
        "MLX_WORLD_SIZE": "1",  # sans cette valeur le runner part en distribue
        "MLX_RANK": "0",
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODE": "tensor",
        "RUNNER_BATCH": "1" if batch else "0",
        "RUNNER_BATCH_SIZE": str(BATCH_SIZE),
        "HF_HUB_OFFLINE": "1",
        # Sans elle le debit par requete est divise par deux (mesure 2026-12-11, LFM3 8 bits en lot).
        "MLX_METAL_FAST_SYNCH": "1",
    }
    return [str(python), str(DEFAULT_RUNNER)], env


def drafter_runner_command(
    python: str, model_path: str | Path, draft_path: str | Path | None = None
) -> tuple[list[str], dict[str, str]]:
    """Commande et environnement du runner mlx-vlm (`VLM_RUNNER`), avec ou sans drafter.

    `draft_path` : dossier du drafter speculatif, ou None pour un modele sans brouillon (modele vision
    seul). Sans brouillon, `RUNNER_DRAFT_MODEL` n'est pas posee.

    Pas de `MLX_METAL_FAST_SYNCH` ici : avec elle la generation speculative se fige dans `mx.async_eval`
    (mesure sur Mac mini M4, mlx 0.32.3 : 4 blocages sur 8, 0 sur 8 sans ; voir ml-explore/mlx#3830, #3142).
    """
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "HF_HUB_OFFLINE": "1",
    }
    if draft_path is not None:
        env["RUNNER_DRAFT_MODEL"] = str(Path(draft_path).expanduser().resolve())
    return [str(python), str(VLM_RUNNER)], env


def embed_runner_command(python: str, model_path: str | Path) -> tuple[list[str], dict[str, str]]:
    """Commande et environnement du runner d'embeddings, avec le dossier du modele d'embeddings."""
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "HF_HUB_OFFLINE": "1",
    }
    return [str(python), str(EMBED_RUNNER)], env


def _runner_pythonpath() -> str:
    """PYTHONPATH d'un runner qui importe le paquet `one` (dossier `engine/` en tete)."""
    engine_root = str(Path(__file__).resolve().parents[1])
    existing_pp = os.environ.get("PYTHONPATH", "")
    return f"{engine_root}{os.pathsep}{existing_pp}" if existing_pp else engine_root


def splash_runner_command(
    python: str,
    model_path: str | Path,
    model_id: str,
    splash_bin: str | Path,
    draft_path: str | Path | None,
    cache_dir: str | Path | None = None,
    cache_size: str = "16G",
    slots: int = 4,
) -> tuple[list[str], dict[str, str]]:
    """Commande et environnement du runner Splash (`SPLASH_RUNNER`), avec cache SSD et concurrence.

    `draft_path` est None pour un modele du Hub (recette `splash.json`) : Splash prend le brouillon de sa
    famille.
    """
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODEL_ID": model_id,
        "RUNNER_SPLASH_BIN": str(Path(splash_bin).expanduser().resolve()),
        "RUNNER_SPLASH_DISK": cache_size,
        "RUNNER_SLOTS": str(max(1, slots)),
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": _runner_pythonpath(),
    }
    if draft_path is not None:
        env["RUNNER_DRAFT_MODEL"] = str(Path(draft_path).expanduser().resolve())
    if cache_dir is not None:
        env["RUNNER_SPLASH_CACHE"] = str(Path(cache_dir).expanduser().resolve())
    return [str(python), str(SPLASH_RUNNER)], env


def neutrino_runner_command(
    python: str,
    model_path: str | Path,
    model_id: str,
    target_launcher: str | Path,
    weights: str | Path,
    draft: str | Path | None,
    home: str | Path,
) -> tuple[list[str], dict[str, str]]:
    """Commande et environnement du runner Neutrino-2 (`NEUTRINO_RUNNER`), avec le lanceur `fermion`.

    `draft` est None pour un modele sans brouillon : fermion tourne alors avec `--no-spec`.
    """
    env = {
        "RUNNER_MODEL": str(Path(model_path).expanduser().resolve()),
        "RUNNER_MODEL_ID": model_id,
        "RUNNER_FERMION_BIN": str(Path(target_launcher).expanduser().resolve()),
        "RUNNER_WEIGHTS": str(Path(weights).expanduser().resolve()),
        "RUNNER_FERMION_HOME": str(Path(home).expanduser().resolve()),
        "RUNNER_SLOTS": str(NEUTRINO_SLOTS),
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": _runner_pythonpath(),
    }
    if draft is not None:
        env["RUNNER_DRAFT_MODEL"] = str(Path(draft).expanduser().resolve())
    return [str(python), str(NEUTRINO_RUNNER)], env


def _fermer(tube) -> None:
    """Ferme un tube de sous-processus. Sans effet s'il est absent, deja ferme ou casse."""
    if tube is None:
        return
    try:
        tube.close()
    except (OSError, ValueError):
        pass


def _iter_queue(q: queue.Queue[dict]) -> Iterator[dict]:
    """Rend les evenements d'une requete jusqu'a son terminal, terminal inclus."""
    while True:
        event = q.get()
        yield event
        if event.get("event") in TERMINAL_EVENTS:
            return


class Runner:
    """Un processus runner. Etats : absent, loading, ready, busy, stopping, error."""

    def __init__(self, command: list[str], env: dict[str, str], clock=time.monotonic):
        self.command = command
        self.env = dict(env)
        # Horloge du debit instantane ; injectable pour les tests (defaut : `time.monotonic`).
        self._clock = clock
        # Nombre de `gen` simultanes : RUNNER_SLOTS si pose, sinon BATCH_SIZE en mode lot ou 1.
        raw_slots = self.env.get("RUNNER_SLOTS")
        if raw_slots is not None and raw_slots.isdigit() and int(raw_slots) >= 1:
            self.slots = int(raw_slots)
        else:
            self.slots = BATCH_SIZE if self.batch else 1
        self.state = "absent"
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._events: list[dict] = []
        self._stderr: list[str] = []
        self._ready = threading.Event()
        self._threads: list[threading.Thread] = []
        # File de generation, protegee par `_lock`. `_queues` contient toute requete non terminee,
        # active ou en attente ; chacune a sa propre queue d'evenements.
        self._active: set[str] = set()
        self._waiting: collections.deque[dict] = collections.deque()
        self._queues: dict[str, queue.Queue[dict]] = {}
        self._last_tps: float | None = None
        # Activite, protegee par `_lock` : par requete active {phase, done, total, ntoks} ; fenetre
        # glissante de (instant, jetons ajoutes) ; instant du premier jeton de la periode active.
        self._progres: dict[str, dict] = {}
        self._fenetre: collections.deque[tuple[float, int]] = collections.deque()
        self._decode_depuis: float | None = None
        # Evenement `ready` du processus courant, ou None. Protege par `_lock`.
        self._ready_event: dict | None = None
        # Appele avec chaque evenement `done` du runner (compteur de jetons du noeud), ou None.
        self.on_done: Callable[[dict], None] | None = None

    @property
    def batch(self) -> bool:
        """Vrai si ce runner tourne en mode lot (`RUNNER_BATCH=1` dans son environnement)."""
        return self.env.get("RUNNER_BATCH") == "1"

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    @property
    def error(self) -> str | None:
        """Cause de la mort d'un runner qui etait pret : code de sortie et fin de stderr. None sinon.

        Un echec de demarrage n'est pas ici : `start` le leve.
        """
        with self._lock:
            if self.state != "error" or self._ready_event is None:
                return None
            return f"le runner est mort (code {self.returncode})\n{''.join(self._stderr)}".rstrip()

    @property
    def events(self) -> list[dict]:
        with self._lock:
            return list(self._events)

    @property
    def queue_depth(self) -> int:
        """Nombre de requetes en attente, sans la requete active."""
        with self._lock:
            return len(self._waiting)

    @property
    def last_tps(self) -> float | None:
        with self._lock:
            return self._last_tps

    @property
    def activity(self) -> dict:
        """Activite en direct : requetes actives et en file, preremplissage, jetons generes, debit.

        `prefill` est la somme (done, total) des requetes actives en preremplissage, None sinon.
        `tps` est le debit sur la fenetre glissante, None quand rien n'est actif.
        """
        with self._lock:
            maintenant = self._clock()
            self._purger(maintenant)
            actives = [self._progres[r] for r in self._active if r in self._progres]
            pre = [p for p in actives if p["phase"] == "prefill"]
            prefill = None
            if pre:
                prefill = {"done": sum(p["done"] for p in pre), "total": sum(p["total"] for p in pre)}
            return {
                "active": len(self._active),
                "waiting": len(self._waiting),
                "prefill": prefill,
                "decode_tokens": sum(p["ntoks"] for p in actives),
                "tps": self._debit(maintenant) if self._active else None,
            }

    @property
    def ready(self) -> dict | None:
        """Evenement `ready` du processus courant (il porte p. ex. `drafter`), ou None avant `ready`."""
        with self._lock:
            return self._ready_event

    def _read_stdout(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                try:
                    event = json.loads(line)
                except ValueError:
                    continue  # le runner et ses bibliotheques ecrivent parfois du texte libre
                if not isinstance(event, dict):
                    continue
                with self._lock:
                    if proc is not self._proc:
                        return  # ancien processus : il ne touche plus au runner courant
                    self._events.append(event)
                    if event.get("event") == "ready":
                        self._ready_event = event
                        self._ready.set()
                    self._dispatch(event)
        finally:
            _fermer(proc.stdout)  # le lecteur possede son tube : il le ferme a la fin de sa boucle
        with self._lock:
            if proc is self._proc and self.state not in ("stopping", "absent"):
                self.state = "error"
                self._fail_all("runner died")
        self._liberer(proc)

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stderr is not None
        try:
            for line in proc.stderr:
                with self._lock:
                    self._stderr.append(line)
                    del self._stderr[:-STDERR_TAIL]
        finally:
            _fermer(proc.stderr)  # ferme seulement une fois lu jusqu'a l'EOF : `_stderr_tail` le relit

    def _stderr_tail(self) -> str:
        for thread in self._threads:
            thread.join(timeout=2)  # le processus est mort : les tubes se vident vite
        with self._lock:
            return "".join(self._stderr)

    def _liberer(self, proc: subprocess.Popen[str]) -> None:
        """Ferme stdin d'un processus une fois recolte. A appeler hors `_lock` : les lecteurs le prennent.

        Attend la fin du processus au plus `STOP_GRACE_S`. Un processus encore vivant garde son tube
        jusqu'au prochain passage ici (arret, demarrage). Stdout et stderr sont fermes par leurs
        lecteurs a leur EOF : on joint les lecteurs un court instant, sans jamais fermer un tube lu.
        """
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            return
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(timeout=STOP_GRACE_S)
        with self._lock:
            _fermer(proc.stdin)

    def start(self, timeout_s: float) -> dict:
        if self.alive:
            raise RunnerError("le runner tourne deja")
        self.state = "loading"
        self._ready.clear()
        with self._lock:
            self._ready_event = None
        if self._proc is not None:
            self._liberer(self._proc)  # ancien processus : `alive` faux, il est donc recolte
        with self._lock:
            self._events, self._stderr = [], []
            self._active = set()
            self._waiting.clear()
            self._queues.clear()
            self._last_tps = None
            self._remettre_activite()
        try:
            proc = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env={**os.environ, **self.env},
            )
        except OSError as err:
            self.state = "error"
            raise RunnerError(f"le runner n'a pas pu etre lance : {err}") from err
        self._proc = proc
        self._threads = [
            threading.Thread(target=self._read_stdout, args=(proc,), daemon=True),
            threading.Thread(target=self._read_stderr, args=(proc,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        deadline = time.monotonic() + timeout_s
        # `wait` rend la main des que `ready` arrive ; le tour de boucle ne sert qu'a voir une mort.
        while not self._ready.wait(min(0.05, max(0.0, deadline - time.monotonic()))):
            if proc.poll() is not None or time.monotonic() >= deadline:
                break
        if self._ready.is_set():
            self.state = "ready"
            return next(e for e in self.events if e.get("event") == "ready")

        died = proc.poll() is not None
        if not died:
            self._kill(proc)
        self.state = "error"
        reason = "le runner est mort avant ready" if died else f"delai depasse ({timeout_s}s) avant ready"
        tail = self._stderr_tail()  # lit stderr avant que son lecteur ne le ferme
        self._liberer(proc)
        raise RunnerError(f"{reason}\n{tail}")

    @staticmethod
    def _kill(proc: subprocess.Popen[str]) -> None:
        """`terminate`, puis `kill`. Leve RunnerError si le processus survit a SIGKILL."""
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise RunnerError(unkillable_message(proc.pid)) from None

    def stop(self, grace_s: float = 10) -> None:
        """Demande l'arret et laisse `grace_s` au runner pour sortir de lui-meme.

        Le runner ecrit `bye` puis libere Metal et detruit ses objets : on attend la fin du
        processus, pas `bye`. Passe le delai, `terminate` puis `kill`.
        Les requetes actives ou en file recoivent une erreur `runner stopped`.
        """
        proc = self._proc
        with self._lock:
            vivant = proc is not None and proc.poll() is None
            self.state = "stopping" if vivant else "absent"
            self._fail_all("runner stopped")
        if proc is None:
            return
        if vivant:
            try:
                assert proc.stdin is not None
                proc.stdin.write(json.dumps({"cmd": "stop"}) + "\n")
                proc.stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass  # le runner est sorti entre `poll` et l'ecriture : c'est une fin normale
            try:
                proc.wait(timeout=grace_s)
            except subprocess.TimeoutExpired:
                try:
                    self._kill(proc)
                except RunnerError:
                    self.state = "error"
                    raise
            self.state = "absent"
        self._liberer(proc)

    def generate(self, request: dict) -> Iterator[dict]:
        """Met la requete en file et rend ses evenements, du premier jusqu'au terminal inclus.

        Une seule commande `gen` est envoyee au runner a la fois. Si le runner est mort, l'iterateur
        rend une seule erreur `runner died` ; si le runner est absent ou en arret, lève RunnerError.
        """
        req = dict(request)
        if not req.get("id"):
            req["id"] = uuid.uuid4().hex
        rid = req["id"]
        if not isinstance(rid, str):
            raise TypeError("id de requete : une chaine attendue")
        json.dumps(req)  # un champ non serialisable echoue ici, avant toute entree en file
        with self._lock:
            if self.state in ("absent", "stopping", "loading"):
                raise RunnerError(f"runner indisponible (etat {self.state})")
            if self.state in ("ready", "busy") and not self.alive:
                self.state = "error"
                self._fail_all("runner died")
            if self.state == "error":
                dead: queue.Queue[dict] = queue.Queue()
                dead.put({"event": "error", "id": rid, "error": "runner died"})
                return _iter_queue(dead)
            if rid in self._queues:
                raise RunnerError(f"requete {rid!r} deja en cours")
            q: queue.Queue[dict] = queue.Queue()
            self._queues[rid] = q
            self._waiting.append(req)
            self._advance()
        return _iter_queue(q)

    def cancel(self, request_id: str | None = None) -> None:
        """Annule la requete active (defaut) ou une requete en file.

        Active : `cancel` part au runner, qui rend le `done`. En file : elle sort de la file sans
        rien envoyer, et son iterateur rend un seul `done` `cancelled`. Id inconnu : rien.
        """
        with self._lock:
            if request_id is None:
                for target in list(self._active):
                    if not self._send({"cmd": "cancel", "id": target}):
                        self.state = "error"
                        self._fail_all("runner died")
                        return
                return
            if request_id in self._active:
                if not self._send({"cmd": "cancel", "id": request_id}):
                    self.state = "error"
                    self._fail_all("runner died")
                return
            for req in self._waiting:
                if req["id"] == request_id:
                    self._waiting.remove(req)
                    q = self._queues.pop(request_id)
                    q.put({"event": "done", "id": request_id, "finish_reason": "cancelled"})
                    return

    def _advance(self) -> None:
        """Lance les requetes suivantes tant qu'il reste une place active. Appele sous `_lock`."""
        while len(self._active) < self.slots and self._waiting:
            req = self._waiting.popleft()
            self._active.add(req["id"])
            self._progres[req["id"]] = {"phase": None, "done": 0, "total": 0, "ntoks": 0}
            self.state = "busy"
            if not self._send({"cmd": "gen", **req}):
                self.state = "error"
                self._fail_all("runner died")
                return
        if not self._active and self.state == "busy":
            self.state = "ready"

    def _dispatch(self, event: dict) -> None:
        """Route un evenement du runner vers la queue de sa requete. Appele sous `_lock`."""
        if event.get("event") == "done":
            if event.get("tps") is not None:
                self._last_tps = event["tps"]
            # Avant le tri par requete : une generation annulee a tout de meme consomme ses jetons.
            if self.on_done is not None:
                self.on_done(event)
        rid = event.get("id")
        q = self._queues.get(rid) if isinstance(rid, str) else None
        if q is None:
            return
        self._suivre(rid, event)
        if event.get("event") in TERMINAL_EVENTS:
            # Etat mis a jour avant le terminal : le consommateur ne voit jamais un `ready` en retard.
            del self._queues[rid]
            self._progres.pop(rid, None)
            if rid in self._active:
                self._active.discard(rid)
                self._advance()
            if not self._active:
                self._remettre_activite()
        q.put(event)

    def _suivre(self, rid: str, event: dict) -> None:
        """Met a jour les compteurs d'une requete active d'apres son evenement. Appele sous `_lock`.

        Un evenement sans `ntoks` (ancien runner) ne fait bouger que la phase, jamais le compteur.
        """
        progres = self._progres.get(rid) if rid in self._active else None
        if progres is None:
            return
        nom = event.get("event")
        if nom == "progress" and event.get("phase") == "prefill":
            progres["phase"] = "prefill"
            progres["done"] = int(event.get("processed") or 0)
            progres["total"] = int(event.get("total") or 0)
            return
        if nom in ("token", "progress", "tool_delta", "done") and isinstance(event.get("ntoks"), int):
            progres["phase"] = "decode"
            n = event["ntoks"]
            if not isinstance(n, bool) and n > progres["ntoks"]:
                maintenant = self._clock()
                if self._decode_depuis is None:
                    self._decode_depuis = maintenant
                self._fenetre.append((maintenant, n - progres["ntoks"]))
                progres["ntoks"] = n

    def _purger(self, maintenant: float) -> None:
        """Retire de la fenetre les ajouts plus vieux que `FENETRE_DEBIT_S`. Appele sous `_lock`."""
        while self._fenetre and self._fenetre[0][0] < maintenant - FENETRE_DEBIT_S:
            self._fenetre.popleft()

    def _debit(self, maintenant: float) -> float:
        """Jetons de la fenetre divises par sa duree : `FENETRE_DEBIT_S`, ou le temps ecoule depuis le
        premier jeton si la periode est plus courte. Appele sous `_lock`."""
        if self._decode_depuis is None:
            return 0.0
        duree = min(FENETRE_DEBIT_S, maintenant - self._decode_depuis)
        if duree <= 0:
            return 0.0
        return round(sum(d for _, d in self._fenetre) / duree, 1)

    def _remettre_activite(self) -> None:
        """Remet a zero les compteurs d'activite (plus rien en cours). Appele sous `_lock`."""
        self._progres.clear()
        self._fenetre.clear()
        self._decode_depuis = None

    def _fail_all(self, message: str) -> None:
        """Termine la requete active et toutes celles en file par une erreur. Appele sous `_lock`.

        L'appelant fixe `state` avant d'appeler : le consommateur qui voit l'erreur voit aussi l'etat.
        """
        pending = list(self._queues.items())
        self._queues.clear()
        self._active = set()
        self._waiting.clear()
        self._remettre_activite()
        for rid, q in pending:
            q.put({"event": "error", "id": rid, "error": message})

    def _send(self, obj: dict) -> bool:
        """Ecrit une ligne JSON sur stdin du runner. Faux si le tube est casse."""
        proc = self._proc
        if proc is None or proc.stdin is None:
            return False
        try:
            proc.stdin.write(json.dumps(obj) + "\n")
            proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            return False
        return True
