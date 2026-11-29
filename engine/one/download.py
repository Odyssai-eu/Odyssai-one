"""Telechargement des fichiers d'un modele dans `models_dir`. Bibliotheque standard seule.

Un telechargement a la fois. Les fichiers arrivent dans `<id>.partial/`, qui devient `<id>` quand tous
sont verifies (taille et sha256). Reprise par `Range` pour les fichiers coupes.

`start` rend la main sans rien hacher : le controle de place se fait sur les tailles seulement, puis le
thread verifie les fichiers deja presents (etat `verifying`), et ne passe a `running` qu'au premier fichier a
telecharger. Aucune exception ne sort du thread : tout echec finit dans l'etat `error`, et une annulation dans
l'etat `cancelled`.

Le moteur sert a la synchronisation depuis le master (`sync_replica`). Les options de `start` portent ce qui
varie : l'URL de chaque fichier, l'ouverture de la requete (signature), l'origine ecrite a la fin, le nombre
de nouvelles tentatives sur erreur reseau, et le dossier installe a reutiliser (`reuse`).
"""

from __future__ import annotations

import http.client
import json
import os
import shutil
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlsplit

# `sha256_file`, `HashCancelled` et `ORIGIN_NAME` vivent dans `models`. L'origine documente le
# telechargement, sans confiance.
from one.models import ORIGIN_NAME, HashCancelled, sha256_file

# Espace libre garde en plus des octets restants : le disque ne doit jamais tomber a zero.
MARGIN_BYTES = 2 * 1024**3
PARTIAL_SUFFIX = ".partial"
# Attente maximale entre deux tentatives sur erreur reseau.
RETRY_CAP_S = 30
USER_AGENT = "odyssai-one"
# Seules ces machines locales peuvent etre jointes en http (tests et developpement).
LOCAL_HOSTS = ("127.0.0.1", "localhost")


class NotEnoughDisk(Exception):
    """Pas assez de place. `needed_bytes` = octets restants + marge ; `free_bytes` = place libre."""

    def __init__(self, needed_bytes: int, free_bytes: int):
        super().__init__(f"espace disque insuffisant : {needed_bytes} o requis, {free_bytes} o libres")
        self.needed_bytes = needed_bytes
        self.free_bytes = free_bytes


class DownloadBusy(Exception):
    """Un telechargement tourne deja. Renvoyee en 409."""


class _Halt(Exception):
    """Arret d'un telechargement. `message` None : annulation ; sinon erreur (le message nomme le fichier)."""

    def __init__(self, message: str | None):
        super().__init__(message or "annule")
        self.message = message


class _Network(_Halt):
    """Coupure reseau en cours de fichier : une nouvelle tentative (reprise par `Range`) est possible."""


@dataclass(frozen=True)
class _Source:
    """Ce qui distingue une ouverture : URL des fichiers, requete, origine, tentatives."""

    url_for: Callable[[dict, str], str]
    open_url: Callable[[str, dict, float], Any] | None
    origin: dict | None
    retries: int


def allowed_url(url: str) -> bool:
    """Vrai pour https, et pour http vers une machine locale seulement (tests et developpement)."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and parts.hostname in LOCAL_HOSTS


def file_url(entry: dict, path: str) -> str:
    """URL d'un fichier : `base_url` de la source `url`, suivi du chemin. Chaque segment est encode."""
    source = entry["source"]
    if source.get("type") != "url":
        raise ValueError(f"source non prise en charge : {source.get('type')!r} (attendu : url)")
    quoted = "/".join(quote(segment) for segment in path.split("/"))
    return f"{source['base_url'].rstrip('/')}/{quoted}"


def _size_of(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _is_size(path: Path, size: int) -> bool:
    """Vrai si `path` est un fichier de taille exactement `size`. Ne lit pas son contenu."""
    return path.is_file() and _size_of(path) == size


def _link(source: Path, dest: Path) -> bool:
    """Lien en dur de `source` vers `dest` (meme disque, pas de place prise). Faux si impossible."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        os.link(source, dest)
    except OSError:
        return False
    return True


def _default_free(path: Path) -> int:
    """Place libre du systeme de fichiers qui porte `path` (ou son plus proche parent existant)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


class Downloads:
    """Gestionnaire de telechargements. Sur entre threads : un seul actif, les etats sont proteges."""

    def __init__(
        self,
        models_dir: Path,
        timeout_s: float = 30,
        free_bytes: Callable[[Path], int] | None = None,
        chunk_size: int = 1 << 20,
        on_installed: Callable[[Path, dict], None] | None = None,
        retry_base_s: float = 1.0,
        hasher: Callable[[Path], str] | None = None,
    ):
        self.models_dir = models_dir
        self.timeout_s = timeout_s
        self.chunk_size = chunk_size
        # Base de l'attente entre deux tentatives : min(2 ** n * retry_base_s, RETRY_CAP_S).
        self.retry_base_s = retry_base_s
        # Hacheur des fichiers (verification et apres telechargement). None : `sha256_file`, interruptible
        # entre deux blocs. Un hacheur injecte n'est appele qu'entre deux fichiers pour l'annulation.
        self.hasher = hasher
        self._free_bytes = free_bytes or _default_free
        # Appele avec le dossier installe et l'entree du modele, juste avant l'etat `done`.
        self._on_installed = on_installed
        self._lock = threading.Lock()
        self._states: dict[str, dict] = {}  # ordre = du plus ancien au plus recent
        self._active: str | None = None  # id du telechargement reserve ou en cours
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None

    # --- API publique -----------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        """Vrai si un telechargement est reserve ou en cours, quel que soit son id."""
        with self._lock:
            return self._active is not None

    def set_models_dir(self, path: Path) -> None:
        """Change le dossier des modeles, sans redemarrage. Leve `DownloadBusy` si un telechargement tourne.

        Le controle et le changement se font sous le meme verrou que `start` : aucun transfert ne peut
        demarrer entre les deux. Les transferts suivants ecrivent dans le nouveau dossier.
        """
        with self._lock:
            if self._active is not None:
                raise DownloadBusy(f"un téléchargement est déjà en cours : {self._active}")
            self.models_dir = path

    def start(
        self,
        entry: dict,
        *,
        url_for: Callable[[dict, str], str] | None = None,
        open_url: Callable[[str, dict, float], Any] | None = None,
        origin: dict | None = None,
        retries: int = 0,
        reuse: Path | None = None,
        reuse_only: bool = False,
    ) -> dict:
        """Lance le telechargement de `entry` (entree normalisee). Rend l'etat initial, `verifying`.

        Par defaut : URL de la source `url` (`file_url`), requete ouverte par `urllib`, origine `url`,
        aucune nouvelle tentative. `open_url(url, headers, timeout)` rend la reponse : la synchro y signe
        ses requetes. Avec `open_url`, le controle `allowed_url` n'est pas applique (la securite vient de
        l'appelant). `retries` : nouvelles tentatives sur erreur reseau en cours de fichier ; une empreinte
        fausse est alors retelechargee une fois depuis zero.

        `reuse` : dossier installe du meme id. Ses fichiers identiques au manifeste sont verifies dans le
        thread puis relies (liens durs) dans `.partial`, sans telechargement. `reuse_only` : ce dossier ne
        contient rien d'autre que le manifeste ; si tous ses fichiers sont identiques, rien n'est ecrit et
        l'etat passe directement a `done`.

        Leve `DownloadBusy` si un telechargement tourne, `NotEnoughDisk` si la place manque (controle sur les
        tailles, synchrone, sans hachage). Rien n'est cree sur disque dans ces cas.
        """
        model_id = entry["id"]
        source = _Source(url_for or file_url, open_url, origin, retries)
        with self._lock:
            if self._active is not None:
                raise DownloadBusy(f"un téléchargement est déjà en cours : {self._active}")
            self._active = model_id
            cancel = self._cancel = threading.Event()
        try:
            self._plan(entry, reuse)
        except BaseException:
            with self._lock:
                self._active = None
            raise
        state = {
            "id": model_id,
            "state": "verifying",
            "bytes_done": 0,
            "bytes_total": sum(item["size"] for item in entry["files"]),
            "error": None,
        }
        with self._lock:
            self._states.pop(model_id, None)
            self._states[model_id] = state
            self._thread = threading.Thread(
                target=self._run,
                args=(entry, state, cancel, source, reuse, reuse_only),
                name=f"download-{model_id}",
                daemon=True,
            )
            thread = self._thread
            snapshot = dict(state)
        thread.start()
        return snapshot

    def cancel(self, model_id: str) -> bool:
        """Demande l'arret du telechargement en cours de `model_id`. Faux si rien ne tourne pour lui."""
        with self._lock:
            if self._active != model_id or self._cancel is None:
                return False
            self._cancel.set()
            return True

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(state) for state in self._states.values()]

    def wait(self, timeout: float) -> bool:
        """Attend la fin du thread courant, au plus `timeout` s. Vrai si plus rien ne tourne."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def shutdown(self, timeout_s: float) -> None:
        """Annule le telechargement en cours, s'il y en a un, et attend au plus `timeout_s` s."""
        with self._lock:
            if self._active is not None and self._cancel is not None:
                self._cancel.set()
        self.wait(timeout_s)

    # --- planification (synchrone, sur les tailles seulement) ---------------------------------

    def _partial_dir(self, entry: dict) -> Path:
        return self.models_dir / (entry["id"] + PARTIAL_SUFFIX)

    def _plan(self, entry: dict, reuse: Path | None) -> None:
        """Controle de place. Ne lit aucun contenu : leve `NotEnoughDisk` si la place ne suffit pas.

        Compte pour sa taille presente un fichier de `.partial` de taille inferieure ou egale a l'attendue ;
        un fichier plus grand compte pour zero (il sera supprime). Un fichier de `reuse` de la taille attendue
        compte pour sa taille : il sera relie, sans octets nouveaux s'il est valide.
        """
        partial = self._partial_dir(entry)
        total = 0
        counted = 0
        for item in entry["files"]:
            size = item["size"]
            total += size
            have = _size_of(partial / item["path"])
            if have > size:
                have = 0
            if have < size and reuse is not None and _is_size(reuse / item["path"], size):
                have = size
            counted += have
        remaining = total - counted
        free = self._free_bytes(self.models_dir)
        # Rien a ecrire (tout est deja la) : pas de marge exigee, comme avant la verification dans le thread.
        if remaining > 0 and free < remaining + MARGIN_BYTES:
            raise NotEnoughDisk(remaining + MARGIN_BYTES, free)

    # --- thread -----------------------------------------------------------------------------

    def _update(self, target: dict, **fields: Any) -> None:
        with self._lock:
            target.update(fields)

    def _count(self, state: dict, counters: dict[str, int], path: str, n: int) -> None:
        with self._lock:
            counters[path] = n
            state["bytes_done"] = sum(counters.values())

    def _digest(self, path: Path, cancel: threading.Event) -> str:
        """Empreinte sha256 de `path`. Annulation pendant le hachage : `_Halt` sans message."""
        try:
            if self.hasher is None:
                return sha256_file(path, cancel)
            if cancel.is_set():
                raise _Halt(None)
            return self.hasher(path)
        except HashCancelled:
            raise _Halt(None) from None

    def _run(
        self,
        entry: dict,
        state: dict,
        cancel: threading.Event,
        source: _Source,
        reuse: Path | None,
        reuse_only: bool,
    ) -> None:
        try:
            self._fetch_all(entry, state, cancel, source, reuse, reuse_only)
        except _Halt as halt:
            if halt.message is None:
                self._update(state, state="cancelled")
            else:
                self._update(state, state="error", error=halt.message)
        except Exception as err:
            self._update(state, state="error", error=f"erreur inattendue : {err}")
        finally:
            with self._lock:
                self._active = None

    def _fetch_all(
        self,
        entry: dict,
        state: dict,
        cancel: threading.Event,
        source: _Source,
        reuse: Path | None,
        reuse_only: bool,
    ) -> None:
        partial = self._partial_dir(entry)
        counters = dict.fromkeys((item["path"] for item in entry["files"]), 0)
        from_partial, from_reuse = self._verify(entry, partial, reuse, state, cancel, counters)
        if reuse is not None and reuse_only and len(from_reuse) == len(entry["files"]):
            # Dossier installe, identique et sans rien d'autre : rien n'est ecrit, rien n'est telecharge.
            self._update(state, state="done", bytes_done=state["bytes_total"], error=None)
            return
        partial.mkdir(parents=True, exist_ok=True)
        valid = set(from_partial)
        for path in from_reuse:
            if _link(reuse / path, partial / path):
                valid.add(path)
            else:
                # Lien impossible : le fichier n'est pas compte, il sera telecharge.
                self._count(state, counters, path, 0)
        missing = [item for item in entry["files"] if item["path"] not in valid]
        if missing:
            self._update(state, state="running")
        for item in missing:
            self._fetch(entry, item, partial, state, cancel, counters, source)
        self._finish(entry, partial, state, source.origin)

    def _verify(
        self,
        entry: dict,
        partial: Path,
        reuse: Path | None,
        state: dict,
        cancel: threading.Event,
        counters: dict[str, int],
    ) -> tuple[list[str], list[str]]:
        """Hache les fichiers deja presents, dans l'ordre du manifeste. Rend (valides dans `.partial`, valides
        dans `reuse`). Un fichier de `.partial` de la bonne taille mais faux est supprime. Annulation lue
        entre deux fichiers (et entre deux blocs dans le hacheur par defaut)."""
        from_partial: list[str] = []
        from_reuse: list[str] = []
        for item in entry["files"]:
            if cancel.is_set():
                raise _Halt(None)
            path, size, sha256 = item["path"], item["size"], item["sha256"].lower()
            dest = partial / path
            if _is_size(dest, size):
                if self._digest(dest, cancel) == sha256:
                    from_partial.append(path)
                    self._count(state, counters, path, size)
                    continue
                dest.unlink(missing_ok=True)
            if reuse is not None and _is_size(reuse / path, size):
                if self._digest(reuse / path, cancel) == sha256:
                    from_reuse.append(path)
                    self._count(state, counters, path, size)
        return from_partial, from_reuse

    def _fetch(
        self,
        entry: dict,
        item: dict,
        partial: Path,
        state: dict,
        cancel: threading.Event,
        counters: dict[str, int],
        source: _Source,
    ) -> None:
        """Telecharge un fichier et le verifie. Coupure reseau : reprise, dans la limite de `source.retries`.

        Empreinte fausse : sans tentative (`retries` a 0), erreur ; avec tentatives, le fichier repart de zero
        une seule fois, puis erreur.
        """
        path, size, sha256 = item["path"], item["size"], item["sha256"]
        if cancel.is_set():
            raise _Halt(None)
        url = source.url_for(entry, path)
        if source.open_url is None and not allowed_url(url):
            raise _Halt(f"{path} : URL refusée (https requis, ou 127.0.0.1 / localhost)")
        dest = partial / path
        dest.parent.mkdir(parents=True, exist_ok=True)
        failures = 0
        redone = False
        while True:
            try:
                self._transfer(url, path, size, dest, state, cancel, counters, source.open_url)
            except _Network as err:
                if failures >= source.retries:
                    raise _Halt(err.message) from None
                wait = min(2**failures * self.retry_base_s, RETRY_CAP_S)
                failures += 1
                if cancel.wait(wait):
                    raise _Halt(None) from None
                continue
            if self._digest(dest, cancel) == sha256.lower():
                self._count(state, counters, path, size)
                return
            dest.unlink(missing_ok=True)
            self._count(state, counters, path, 0)
            if source.retries == 0 or redone:
                raise _Halt(f"{path} : empreinte sha256 fausse, fichier supprimé")
            redone = True

    def _transfer(
        self,
        url: str,
        path: str,
        size: int,
        dest: Path,
        state: dict,
        cancel: threading.Event,
        counters: dict[str, int],
        open_url: Callable[[str, dict, float], Any] | None,
    ) -> None:
        """Une tentative : ecrit la suite du fichier depuis le disque. Rend quand `size` est atteint.

        Coupure reseau : leve `_Network` (le partiel reste sur disque). Autres echecs : `_Halt`.
        """
        offset = _size_of(dest)
        if offset >= size:
            # Trop grand, ou de bonne taille mais non valide (sinon saute) : on repart de zero.
            dest.unlink(missing_ok=True)
            offset = 0
        self._count(state, counters, path, offset)
        headers = {"User-Agent": USER_AGENT}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        try:
            if open_url is None:
                request = urllib.request.Request(url, headers=headers)
                response = urllib.request.urlopen(request, timeout=self.timeout_s)
            else:
                response = open_url(url, headers, self.timeout_s)
        except urllib.error.HTTPError as err:
            raise _Halt(f"{path} : HTTP {err.code}") from None
        except (OSError, http.client.HTTPException) as err:
            raise _Network(f"{path} : réseau : {err}") from None
        with response:
            if response.status == 206:
                content_range = response.headers.get("Content-Range") or ""
                if not content_range.startswith(f"bytes {offset}-"):
                    dest.unlink(missing_ok=True)
                    self._count(state, counters, path, 0)
                    raise _Halt(f"{path} : reprise refusée (Content-Range inattendu)")
                mode = "ab"
            elif response.status == 200:
                # Le serveur ignore `Range` (ou il n'y en a pas) : le corps repart de zero.
                offset, mode = 0, "wb"
                self._count(state, counters, path, 0)
            else:
                raise _Halt(f"{path} : HTTP {response.status}")
            written = offset
            try:
                with dest.open(mode) as out:
                    while True:
                        if cancel.is_set():
                            raise _Halt(None)
                        block = response.read(self.chunk_size)
                        if not block:
                            break
                        if written + len(block) > size:
                            dest.unlink(missing_ok=True)
                            self._count(state, counters, path, 0)
                            raise _Halt(f"{path} : plus grand que prévu ({size} o)")
                        out.write(block)
                        written += len(block)
                        self._count(state, counters, path, written)
            except (OSError, http.client.HTTPException) as err:
                raise _Network(f"{path} : téléchargement interrompu : {err}") from None
        if written != size:
            raise _Network(f"{path} : {written} o reçus sur {size} o (connexion interrompue)")

    def _finish(self, entry: dict, partial: Path, state: dict, origin: dict | None) -> None:
        if origin is None:
            origin = {
                "source": "url",
                "id": entry["id"],
                "files": {item["path"]: item["sha256"] for item in entry["files"]},
            }
        (partial / ORIGIN_NAME).write_text(json.dumps(origin, ensure_ascii=False), encoding="utf-8")
        final = self.models_dir / entry["id"]
        try:
            if final.is_dir() and not final.is_symlink():
                shutil.rmtree(final)
            final.parent.mkdir(parents=True, exist_ok=True)
            partial.rename(final)
        except OSError as err:
            raise _Halt(f"{entry['id']} : déplacement vers {final} impossible : {err}") from None
        if self._on_installed is not None:
            try:
                self._on_installed(final, entry)
            except Exception as err:
                raise _Halt(f"{entry['id']} : enregistrement de la confiance impossible : {err}") from None
        self._update(state, state="done", bytes_done=state["bytes_total"], error=None)
