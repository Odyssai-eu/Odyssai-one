"""Master side of synchronization: manifest of a local model and choice of the file to serve.

A replica receives the model from the master (not all models come from Hugging Face). This module describes
a model by its files and their sha256 fingerprints, and says which file to serve for a requested path.
Standard library only. No network here: the routes are in `server.py`.

Single rule: we only serve what the manifest lists.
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
# Names excluded everywhere in a model's folder, both files and folders.
EXCLUDED_PREFIX = ".odyssai-one-"
EXCLUDED_NAMES = frozenset({".DS_Store", ".git", ".cache"})
_RANGE_RE = re.compile(r"bytes=([0-9]+)-")


def _excluded(name: str) -> bool:
    return name.startswith(EXCLUDED_PREFIX) or name in EXCLUDED_NAMES


def model_files(model_dir: Path) -> list[str]:
    """Relative paths (with `/`) of the model's servable files, sorted.

    A link to a file is listed if its target exists, wherever it is (Hugging Face cache: the
    weights are links to `blobs/`). A link to a folder is only followed if it stays inside the
    model; a broken link is ignored. Followed folders never loop back to an ancestor.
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
    """Model manifest: `{"id", "files": [{"path", "size", "sha256"}], "total_bytes"}`.

    Fingerprints are kept in `MANIFEST_NAME`, at the root of the model. A file whose size
    and `mtime_ns` have not changed is not re-read. The cache is only rewritten if it changed; an
    unreadable cache is ignored. One lock per folder: two simultaneous requests do not hash twice.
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
                # Stat before hashing: if the file changes during reading, the cache asks for it again.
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
    """The file to serve for `rel`, or None. Only what `model_files` lists is served."""
    if not rel or rel.startswith("/") or "\\" in rel:
        return None
    if any(segment in ("", "..") for segment in rel.split("/")):
        return None
    if rel not in set(model_files(Path(model_dir))):
        return None
    return Path(model_dir) / rel


def parse_range(header: str | None, size: int) -> tuple[int, int] | None | Literal["invalid"]:
    """Range requested by `Range`. Only the `bytes=N-` form is understood.

    Returns `(N, size-1)`, or None without a range (header absent, or empty file requested from 0).
    Returns "invalid" if the form is different, if N is not a positive integer, or if N >= size.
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


# --- fingerprint cache ---------------------------------------------------------------------------------

_locks_guard = threading.Lock()
_locks: dict[str, threading.Lock] = {}


def _lock_for(model_dir: Path) -> threading.Lock:
    key = os.path.realpath(model_dir)
    with _locks_guard:
        return _locks.setdefault(key, threading.Lock())


def _read_cache(model_dir: Path) -> dict | None:
    """JSON content of the cache, as is. None if absent, unreadable or not an object."""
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
    """Atomic write (temporary file then rename). A write failure does nothing else."""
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
