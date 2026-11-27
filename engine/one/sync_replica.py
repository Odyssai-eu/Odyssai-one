"""Cote replica de la synchronisation : lire le manifeste d'un master, recevoir le modele.

Le master sert un modele (`sync_master.py`, routes `/cluster/model/*` signees). Ce module le recoit : il lit
le manifeste, puis confie les fichiers au moteur de `download.py` (reprise, empreintes, disque, annulation),
en signant chaque requete avec le secret de grappe. Bibliotheque standard seule. Aucun reseau ailleurs que
vers le master appele.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from one import models, sync_master
from one.cluster_auth import signed_request
from one.download import PARTIAL_SUFFIX, DownloadBusy, Downloads, NotEnoughDisk

# Nouvelles tentatives sur coupure reseau, par fichier (en plus de la tentative initiale).
RETRIES = 5
# Plafond de taille d'un manifeste, comme celui du catalogue.
MAX_MANIFEST = 5 * 1024 * 1024
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
# `hote:port` ou `[adresse IPv6]:port`, tel que le serveur le construit.
_MASTER_RE = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.\-]+):[0-9]{1,5}")

IDLE: dict[str, Any] = {"id": None, "state": "idle", "bytes_done": 0, "bytes_total": 0, "error": None}


class SyncError(Exception):
    """Synchronisation impossible : manifeste invalide, master injoignable ou refusant. Renvoyee en 502."""


def _safe_rel(path: object, max_segments: int | None = None) -> bool:
    """Chemin relatif sur, avec `/`. Pas de `..`, pas de segment vide, pas de `\\`, pas de chemin absolu."""
    if not isinstance(path, str) or not path or "\\" in path or "\0" in path or path.startswith("/"):
        return False
    segments = path.split("/")
    if max_segments is not None and len(segments) > max_segments:
        return False
    return all(
        segment not in ("", ".", "..") and not segment.startswith(sync_master.EXCLUDED_PREFIX)
        for segment in segments
    )


def valid_model_id(model_id: object) -> bool:
    """Identifiant de modele : un chemin relatif sur d'au plus deux segments (meme regle que le catalogue)."""
    return _safe_rel(model_id, 2)


def _checked_manifest(data: object, model_id: str) -> dict:
    if not isinstance(data, dict) or data.get("id") != model_id:
        raise SyncError("manifeste : identifiant différent de celui demandé")
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise SyncError("manifeste : liste de fichiers vide ou absente")
    seen: set[str] = set()
    checked: list[dict] = []
    for item in files:
        if not isinstance(item, dict):
            raise SyncError("manifeste : entrée de fichier invalide")
        path, size, digest = item.get("path"), item.get("size"), item.get("sha256")
        if not _safe_rel(path):
            raise SyncError(f"manifeste : chemin refusé : {path!r}")
        if path in seen:
            raise SyncError(f"manifeste : chemin en double : {path}")
        if type(size) is not int or size < 0:
            raise SyncError(f"manifeste : taille invalide pour {path}")
        if not isinstance(digest, str) or _HEX64.fullmatch(digest) is None:
            raise SyncError(f"manifeste : sha256 invalide pour {path}")
        seen.add(path)
        checked.append({"path": path, "size": size, "sha256": digest.lower()})
    return {"id": model_id, "files": checked, "total_bytes": sum(item["size"] for item in checked)}


def fetch_manifest(master: str, secret: str, model_id: str, timeout_s: float = 10) -> dict:
    """Manifeste de `model_id` sur le master `hote:port`, requete signee. Leve `SyncError` si invalide."""
    if not valid_model_id(model_id):
        raise SyncError(f"identifiant de modèle invalide : {model_id!r}")
    if _MASTER_RE.fullmatch(master) is None:
        raise SyncError("master : forme hôte:port attendue")
    url = f"http://{master}/cluster/model/manifest?id={quote(model_id, safe='')}"
    try:
        with urllib.request.urlopen(signed_request(secret, "GET", url), timeout=timeout_s) as resp:
            raw = resp.read(MAX_MANIFEST + 1)
    except urllib.error.HTTPError as err:
        raise SyncError(f"manifeste refusé par le master (HTTP {err.code})") from None
    except (OSError, http.client.HTTPException) as err:
        raise SyncError(f"master injoignable : {err}") from None
    if len(raw) > MAX_MANIFEST:
        raise SyncError("manifeste trop gros")
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise SyncError("manifeste illisible") from None
    return _checked_manifest(data, model_id)


def entry_from_manifest(manifest: dict) -> dict:
    """Entree au format de `Downloads` (id, files, size_bytes) a partir d'un manifeste verifie."""
    return {
        "id": manifest["id"],
        "files": [dict(item) for item in manifest["files"]],
        "size_bytes": manifest["total_bytes"],
    }


def _same_bytes(path: Path, item: dict) -> bool:
    try:
        return path.stat().st_size == item["size"] and models.sha256_file(path) == item["sha256"]
    except OSError:
        return False


def _local_state(folder: Path, entry: dict) -> tuple[dict[str, bool], bool]:
    """Par fichier du manifeste : vrai si `folder` l'a, identique. Et : vrai si `folder` n'a rien d'autre.

    Lecture seule : rien n'est ecrit dans le dossier local.
    """
    wanted = {item["path"]: item for item in entry["files"]}
    if not folder.is_dir() or folder.is_symlink():
        return {path: False for path in wanted}, False
    present = set(sync_master.model_files(folder))
    same = {path: path in present and _same_bytes(folder / path, item) for path, item in wanted.items()}
    return same, present == set(wanted)


def _link(source: Path, dest: Path) -> bool:
    """Lien en dur de `source` vers `dest` (meme disque, pas de place prise). Faux si impossible."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        os.link(source, dest)
    except OSError:
        return False
    return True


def _signed_opener(secret: str) -> Callable[[str, dict, float], Any]:
    """Ouverture des requetes de fichier : chaque requete est signee au moment de l'envoi."""

    def open_url(url: str, headers: dict, timeout: float) -> Any:
        request = signed_request(secret, "GET", url)
        for name, value in headers.items():
            request.add_header(name, value)
        return urllib.request.urlopen(request, timeout=timeout)

    return open_url


class Puller:
    """Recoit un modele du master. Un `pull` a la fois ; le transfert passe par `downloads` (partage)."""

    def __init__(self, downloads: Downloads, secret: Callable[[], str | None]):
        self.downloads = downloads
        self._secret = secret
        self._pull_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._model_id: str | None = None
        # Vrai : etat tire de `downloads`. Faux : le dernier `pull` a conclu sans transfert (a jour, refus).
        self._from_downloads = False
        self._own: dict[str, Any] = dict(IDLE)

    def state(self) -> dict:
        with self._state_lock:
            model_id, from_downloads, own = self._model_id, self._from_downloads, dict(self._own)
        if model_id is None:
            return dict(IDLE)
        if from_downloads:
            for item in self.downloads.list():
                if item["id"] == model_id:
                    return {key: item[key] for key in ("id", "state", "bytes_done", "bytes_total", "error")}
        return own

    def pull(self, master: str, model_id: str) -> dict:
        """Recoit `model_id` du master `hote:port`. Rend l'etat ; le transfert, lui, tourne en arriere-plan.

        Leve `SyncError` (sans secret, manifeste invalide, master injoignable) et `DownloadBusy`.
        Disque insuffisant : etat `error` avec `error == "not_enough_disk"`, rien n'est cree.
        """
        secret = self._secret()
        if not secret:
            raise SyncError("aucun secret de grappe : appairage requis")
        if _MASTER_RE.fullmatch(master) is None:
            raise SyncError("master : forme hôte:port attendue")
        with self._pull_lock:
            manifest = fetch_manifest(master, secret, model_id)
            entry = entry_from_manifest(manifest)
            folder = self.downloads.models_dir / model_id
            same, nothing_extra = _local_state(folder, entry)
            if nothing_extra and all(same.values()):
                return self._settle(model_id, "done", entry, None)
            if self.downloads.busy:
                raise DownloadBusy("un téléchargement est déjà en cours")
            # Meme calcul de place que `start`, avant de toucher au disque : refus sans rien creer.
            try:
                self.downloads._plan(entry)
            except NotEnoughDisk:
                return self._settle(model_id, "error", entry, "not_enough_disk")
            partial = self.downloads.models_dir / (model_id + PARTIAL_SUFFIX)
            for item in entry["files"]:
                if same[item["path"]]:
                    _link(folder / item["path"], partial / item["path"])
            origin = {
                "source": "master",
                "id": model_id,
                "files": {item["path"]: item["sha256"] for item in entry["files"]},
            }
            quoted_id = quote(model_id, safe="")

            def url_for(_entry: dict, path: str) -> str:
                return f"http://{master}/cluster/model/file?id={quoted_id}&path={quote(path, safe='')}"

            try:
                self.downloads.start(
                    entry,
                    url_for=url_for,
                    open_url=_signed_opener(secret),
                    origin=origin,
                    retries=RETRIES,
                )
            except NotEnoughDisk:
                return self._settle(model_id, "error", entry, "not_enough_disk")
            with self._state_lock:
                self._model_id, self._from_downloads = model_id, True
        return self.state()

    def _settle(self, model_id: str, outcome: str, entry: dict, error: str | None) -> dict:
        """Etat final d'un `pull` qui ne transfere pas (a jour ou refuse)."""
        total = entry["size_bytes"]
        with self._state_lock:
            self._model_id, self._from_downloads = model_id, False
            self._own = {
                "id": model_id,
                "state": outcome,
                "bytes_done": total if outcome == "done" else 0,
                "bytes_total": total,
                "error": error,
            }
        return self.state()
