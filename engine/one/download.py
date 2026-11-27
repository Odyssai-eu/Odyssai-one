"""Telechargement des fichiers d'un modele du catalogue dans `models_dir`. Bibliotheque standard seule.

Un telechargement a la fois. Les fichiers arrivent dans `<id>.partial/`, qui devient `<id>` quand tous
sont verifies (taille et sha256). Reprise par `Range` pour les fichiers coupes. Aucune exception ne sort
du thread : tout echec finit dans l'etat `error`, et une annulation dans l'etat `cancelled`.
"""

from __future__ import annotations

import http.client
import json
import shutil
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from one.catalog import USER_AGENT, allowed_url

# `sha256_file` et `ORIGIN_NAME` vivent dans `models`. L'origine documente le telechargement, sans confiance.
from one.models import ORIGIN_NAME, sha256_file

# Espace libre garde en plus des octets restants : le disque ne doit jamais tomber a zero.
MARGIN_BYTES = 2 * 1024**3
PARTIAL_SUFFIX = ".partial"


class NotEnoughDisk(Exception):
    """Pas assez de place. `needed_bytes` = octets restants + marge ; `free_bytes` = place libre."""

    def __init__(self, needed_bytes: int, free_bytes: int):
        super().__init__(f"espace disque insuffisant : {needed_bytes} o requis, {free_bytes} o libres")
        self.needed_bytes = needed_bytes
        self.free_bytes = free_bytes


class DownloadBusy(Exception):
    """Un telechargement tourne deja. Renvoyee en 409."""


class UnknownModel(Exception):
    """Id absent du catalogue. Renvoyee en 404."""


class _Halt(Exception):
    """Arret d'un telechargement. `message` None : annulation ; sinon erreur (le message nomme le fichier)."""

    def __init__(self, message: str | None):
        super().__init__(message or "annule")
        self.message = message


def file_url(entry: dict, path: str) -> str:
    """URL d'un fichier du modele. Chaque segment du chemin est encode."""
    quoted = "/".join(quote(segment) for segment in path.split("/"))
    source = entry["source"]
    if source["type"] == "url":
        return f"{source['base_url'].rstrip('/')}/{quoted}"
    return f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/{quoted}"


def _size_of(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _matches(path: Path, sha256: str) -> bool:
    return path.is_file() and sha256_file(path) == sha256.lower()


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
    ):
        self.models_dir = models_dir
        self.timeout_s = timeout_s
        self.chunk_size = chunk_size
        self._free_bytes = free_bytes or _default_free
        # Appele avec le dossier installe et l'entree du catalogue, juste avant l'etat `done`.
        self._on_installed = on_installed
        self._lock = threading.Lock()
        self._states: dict[str, dict] = {}  # ordre = du plus ancien au plus recent
        self._active: str | None = None  # id du telechargement reserve ou en cours
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None

    # --- API publique -----------------------------------------------------------------------

    def start(self, entry: dict) -> dict:
        """Lance le telechargement de `entry` (entree normalisee du catalogue). Rend l'etat initial.

        Leve `DownloadBusy` si un telechargement tourne, `NotEnoughDisk` si la place manque. Rien n'est
        cree sur disque dans ce cas.
        """
        model_id = entry["id"]
        with self._lock:
            if self._active is not None:
                raise DownloadBusy(f"un téléchargement est déjà en cours : {self._active}")
            self._active = model_id
            cancel = self._cancel = threading.Event()
        try:
            valid, counters = self._plan(entry)
        except BaseException:
            with self._lock:
                self._active = None
            raise
        state = {
            "id": model_id,
            "state": "running",
            "bytes_done": sum(counters.values()),
            "bytes_total": sum(item["size"] for item in entry["files"]),
            "error": None,
        }
        with self._lock:
            self._states.pop(model_id, None)
            self._states[model_id] = state
            self._thread = threading.Thread(
                target=self._run,
                args=(entry, valid, counters, state, cancel),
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

    # --- planification ----------------------------------------------------------------------

    def _partial_dir(self, entry: dict) -> Path:
        return self.models_dir / (entry["id"] + PARTIAL_SUFFIX)

    def _plan(self, entry: dict) -> tuple[set[str], dict[str, int]]:
        """Fichiers deja valides (`valid`) et octets considerés comme presents par fichier (`counters`).

        Un fichier complet et juste compte pour sa taille ; un fichier partiel compte pour ce qu'il a deja
        (il sera repris) ; les autres comptent zero. Leve `NotEnoughDisk` si la place ne suffit pas.
        """
        partial = self._partial_dir(entry)
        valid: set[str] = set()
        counters: dict[str, int] = {}
        for item in entry["files"]:
            dest = partial / item["path"]
            present = _size_of(dest)
            if present == item["size"] and _matches(dest, item["sha256"]):
                valid.add(item["path"])
                counters[item["path"]] = item["size"]
            elif 0 < present < item["size"]:
                counters[item["path"]] = present
            else:
                counters[item["path"]] = 0
        total = sum(item["size"] for item in entry["files"])
        remaining = total - sum(counters.values())
        free = self._free_bytes(self.models_dir)
        if free < remaining + MARGIN_BYTES:
            raise NotEnoughDisk(remaining + MARGIN_BYTES, free)
        return valid, counters

    # --- thread -----------------------------------------------------------------------------

    def _update(self, target: dict, **fields: Any) -> None:
        with self._lock:
            target.update(fields)

    def _count(self, state: dict, counters: dict[str, int], path: str, n: int) -> None:
        with self._lock:
            counters[path] = n
            state["bytes_done"] = sum(counters.values())

    def _run(
        self,
        entry: dict,
        valid: set[str],
        counters: dict[str, int],
        state: dict,
        cancel: threading.Event,
    ) -> None:
        try:
            self._fetch_all(entry, valid, counters, state, cancel)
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
        valid: set[str],
        counters: dict[str, int],
        state: dict,
        cancel: threading.Event,
    ) -> None:
        partial = self._partial_dir(entry)
        partial.mkdir(parents=True, exist_ok=True)
        for item in entry["files"]:
            if item["path"] not in valid:
                self._fetch(entry, item, partial, state, cancel, counters)
        self._finish(entry, partial, state)

    def _fetch(
        self,
        entry: dict,
        item: dict,
        partial: Path,
        state: dict,
        cancel: threading.Event,
        counters: dict[str, int],
    ) -> None:
        """Telecharge un fichier, le verifie. Une erreur garde le partiel, sauf empreinte ou taille fausse."""
        path, size, sha256 = item["path"], item["size"], item["sha256"]
        if cancel.is_set():
            raise _Halt(None)
        url = file_url(entry, path)
        if not allowed_url(url):
            raise _Halt(f"{path} : URL refusée (https requis, ou 127.0.0.1 / localhost)")
        dest = partial / path
        dest.parent.mkdir(parents=True, exist_ok=True)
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
            request = urllib.request.Request(url, headers=headers)
            response = urllib.request.urlopen(request, timeout=self.timeout_s)
        except urllib.error.HTTPError as err:
            raise _Halt(f"{path} : HTTP {err.code}") from None
        except (OSError, http.client.HTTPException) as err:
            raise _Halt(f"{path} : réseau : {err}") from None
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
                raise _Halt(f"{path} : téléchargement interrompu : {err}") from None
        if written != size:
            raise _Halt(f"{path} : {written} o reçus sur {size} o (connexion interrompue)")
        if not _matches(dest, sha256):
            dest.unlink(missing_ok=True)
            self._count(state, counters, path, 0)
            raise _Halt(f"{path} : empreinte sha256 fausse, fichier supprimé")
        self._count(state, counters, path, size)

    def _finish(self, entry: dict, partial: Path, state: dict) -> None:
        origin = {
            "source": "catalog",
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
