"""Cote master de la synchronisation : manifeste d'un modele local et choix du fichier a servir.

Un replica recoit le modele du master (tous les modeles ne viennent pas de Hugging Face). Ce module decrit
un modele par ses fichiers et leurs empreintes sha256, et dit quel fichier servir pour un chemin demande.
Bibliotheque standard seule. Aucun reseau ici : les routes sont dans `server.py`.

Regle unique : on ne sert que ce que le manifeste liste.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Literal

from one import models

MANIFEST_NAME = ".odyssai-one-manifest.json"
# Noms exclus partout dans le dossier d'un modele, fichiers comme dossiers.
EXCLUDED_PREFIX = ".odyssai-one-"
EXCLUDED_NAMES = frozenset({".DS_Store", ".git", ".cache"})
_RANGE_RE = re.compile(r"bytes=([0-9]+)-")


def _excluded(name: str) -> bool:
    return name.startswith(EXCLUDED_PREFIX) or name in EXCLUDED_NAMES


def model_files(model_dir: Path) -> list[str]:
    """Chemins relatifs (avec `/`) des fichiers servables du modele, tries.

    Un lien vers un fichier est listé si sa cible existe, où qu'elle soit (cache Hugging Face : les
    poids sont des liens vers `blobs/`). Un lien vers un dossier n'est suivi que s'il reste dans le
    modele ; un lien cassé est ignoré. Les dossiers suivis ne reviennent jamais sur un ancêtre.
    """
    root = Path(model_dir)
    base = os.path.realpath(root)
    found: list[str] = []

    def walk(folder: str, prefix: str, ancestors: frozenset[str]) -> None:
        try:
            with os.scandir(folder) as iterator:
                entries = list(iterator)
        except OSError:
            return
        for entry in entries:
            if _excluded(entry.name):
                continue
            try:
                is_dir, is_file = entry.is_dir(), entry.is_file()
            except OSError:
                continue
            if is_dir:
                real = os.path.realpath(entry.path)
                if entry.is_symlink() and not Path(real).is_relative_to(base):
                    continue
                if entry.name.endswith(models.PARTIAL_SUFFIX) or real in ancestors:
                    continue
                walk(entry.path, f"{prefix}{entry.name}/", ancestors | {real})
            elif is_file:
                found.append(f"{prefix}{entry.name}")

    walk(str(root), "", frozenset({base}))
    return sorted(found)


def manifest(model_id: str, model_dir: Path) -> dict:
    """Manifeste du modele : `{"id", "files": [{"path", "size", "sha256"}], "total_bytes"}`.

    Les empreintes sont gardees dans `MANIFEST_NAME`, a la racine du modele. Un fichier dont la taille
    et `mtime_ns` n'ont pas bouge n'est pas relu. Le cache n'est reecrit que s'il a change ; un cache
    illisible est ignore. Un verrou par dossier : deux demandes simultanees ne hachent pas deux fois.
    """
    root = Path(model_dir)
    with _lock_for(root):
        raw = _read_cache(root)
        cached = _cached_entries(raw)
        fresh: dict[str, dict] = {}
        files: list[dict] = []
        for rel in model_files(root):
            path = root / rel
            try:
                # Stat avant le hachage : si le fichier change pendant la lecture, le cache le redemande.
                stat = path.stat()
            except OSError:
                continue
            entry = cached.get(rel)
            if entry is None or entry["size"] != stat.st_size or entry["mtime_ns"] != stat.st_mtime_ns:
                try:
                    digest = models.sha256_file(path)
                except OSError:
                    continue
                entry = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
            fresh[rel] = entry
            files.append({"path": rel, "size": entry["size"], "sha256": entry["sha256"]})
        if raw != {"files": fresh}:
            _write_cache(root, fresh)
    return {"id": model_id, "files": files, "total_bytes": sum(item["size"] for item in files)}


def safe_file(model_dir: Path, rel: str) -> Path | None:
    """Le fichier a servir pour `rel`, ou None. Seul ce que `model_files` liste est servi."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return None
    if any(segment in ("", "..") for segment in rel.split("/")):
        return None
    if rel not in set(model_files(Path(model_dir))):
        return None
    return Path(model_dir) / rel


def parse_range(header: str | None, size: int) -> tuple[int, int] | None | Literal["invalid"]:
    """Plage demandee par `Range`. Seule la forme `bytes=N-` est comprise.

    Rend `(N, size-1)`, ou None sans plage (en-tete absent, ou fichier vide demande depuis 0).
    Rend "invalid" si la forme est autre, si N n'est pas un entier positif, ou si N >= size.
    """
    if not header:
        return None
    match = _RANGE_RE.fullmatch(header)
    if match is None:
        return "invalid"
    start = int(match.group(1))
    if size == 0 and start == 0:
        return None
    if start >= size:
        return "invalid"
    return (start, size - 1)


# --- cache des empreintes ------------------------------------------------------------------------------

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


def _lock_for(model_dir: Path) -> threading.Lock:
    key = os.path.realpath(model_dir)
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _read_cache(model_dir: Path) -> dict | None:
    """Contenu JSON du cache, tel quel. None s'il est absent, illisible ou pas un objet."""
    try:
        data = json.loads((model_dir / MANIFEST_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _usable(entry: object) -> bool:
    return (
        isinstance(entry, dict)
        and type(entry.get("size")) is int
        and type(entry.get("mtime_ns")) is int
        and isinstance(entry.get("sha256"), str)
    )


def _cached_entries(raw: dict | None) -> dict[str, dict]:
    files = raw.get("files") if raw is not None else None
    if not isinstance(files, dict):
        return {}
    return {rel: entry for rel, entry in files.items() if _usable(entry)}


def _write_cache(model_dir: Path, files: dict[str, dict]) -> None:
    """Ecriture atomique (fichier temporaire puis renommage). Un echec d'ecriture ne fait rien d'autre."""
    try:
        fd, tmp = tempfile.mkstemp(dir=model_dir, prefix=".odyssai-one-manifest-", suffix=".tmp")
    except OSError:
        return
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump({"files": files}, stream, ensure_ascii=False, sort_keys=True)
        os.replace(tmp, model_dir / MANIFEST_NAME)
    except OSError:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
