"""Catalogue des modeles : manifeste JSON publie en ligne, valide, mis en cache sur disque.

Bibliotheque standard seule. Ne leve jamais vers l'appelant : un echec garde l'etat courant.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

SCHEMA = 1
MAX_BYTES = 5 * 1024 * 1024
USER_AGENT = "odyssai-one"
# Seules ces machines locales peuvent etre jointes en http (tests et developpement).
LOCAL_HOSTS = ("127.0.0.1", "localhost")
DEFAULT_MODE = "normal"
KNOWN_MODES = ("normal", "replica", "decision")
DEFAULT_REVISION = "main"
_SHA256 = re.compile(r"[0-9a-fA-F]{64}")


class CatalogError(Exception):
    """Echec de telechargement ou de lecture du cache. Reste interne a ce module."""


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and value != ""


def _schema_ok(manifest: Any) -> bool:
    return isinstance(manifest, dict) and _is_int(manifest.get("schema")) and manifest["schema"] == SCHEMA


def _safe_id(model_id: str) -> bool:
    """L'id sert de chemin de dossier : au plus deux segments, pas de remontee, pas de segment vide."""
    if ".." in model_id or model_id.startswith("/") or "\\" in model_id:
        return False
    segments = model_id.split("/")
    return len(segments) <= 2 and all(segments) and "." not in segments


def _safe_relative(path: str) -> bool:
    return path != "" and not path.startswith("/") and ".." not in path


def _normalize_source(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    kind = raw.get("type")
    if kind == "hf":
        repo = raw.get("repo")
        if not _non_empty_str(repo):
            return None
        revision = raw.get("revision")
        if not _non_empty_str(revision):
            revision = DEFAULT_REVISION
        return {"type": "hf", "repo": repo, "revision": revision}
    if kind == "url":
        base_url = raw.get("base_url")
        if not (isinstance(base_url, str) and base_url.startswith("https://")):
            return None
        return {"type": "url", "base_url": base_url}
    return None


def _normalize_file(raw: Any) -> dict | None:
    if not isinstance(raw, dict):
        return None
    path, size, sha256 = raw.get("path"), raw.get("size"), raw.get("sha256")
    if not (isinstance(path, str) and _safe_relative(path)):
        return None
    if not (_is_int(size) and size >= 0):
        return None
    if not (isinstance(sha256, str) and _SHA256.fullmatch(sha256)):
        return None
    return {"path": path, "size": size, "sha256": sha256}


def _modes(raw: Any) -> list[str]:
    if not isinstance(raw, list):
        return [DEFAULT_MODE]
    kept: list[str] = []
    for mode in raw:
        if mode in KNOWN_MODES and mode not in kept:
            kept.append(mode)
    return kept or [DEFAULT_MODE]


def _normalize(raw: Any) -> dict | None:
    """Entree normalisee, ou None si elle est ecartee."""
    if not isinstance(raw, dict):
        return None
    model_id = raw.get("id")
    if not (_non_empty_str(model_id) and _safe_id(model_id)):
        return None
    source = _normalize_source(raw.get("source"))
    if source is None:
        return None
    raw_files = raw.get("files")
    if not isinstance(raw_files, list) or not raw_files:
        return None
    files = [_normalize_file(item) for item in raw_files]
    if any(item is None for item in files):
        return None
    name, family, size = raw.get("name"), raw.get("family"), raw.get("size_bytes")
    min_ram, notes = raw.get("min_ram_gb"), raw.get("notes")
    return {
        "id": model_id,
        "name": name if _non_empty_str(name) else model_id,
        "family": family if isinstance(family, str) else None,
        "size_bytes": size if _is_int(size) and size >= 0 else sum(item["size"] for item in files),
        "min_ram_gb": min_ram if _is_number(min_ram) else None,
        "modes": _modes(raw.get("modes")),
        "source": source,
        "files": files,
        "notes": notes if isinstance(notes, str) else "",
    }


def validate(manifest: Any) -> list[dict]:
    """Entrees valides et normalisees du manifeste. Une entree invalide est ecartee, sans exception."""
    if not _schema_ok(manifest):
        return []
    raw_models = manifest.get("models")
    if not isinstance(raw_models, list):
        return []
    kept: list[dict] = []
    seen: set[str] = set()
    for raw in raw_models:
        entry = _normalize(raw)
        if entry is None or entry["id"] in seen:
            continue
        seen.add(entry["id"])
        kept.append(entry)
    return kept


def allowed_url(url: str) -> bool:
    """Vrai pour https, et pour http vers une machine locale seulement (tests et developpement)."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and parts.hostname in LOCAL_HOSTS


def _download(url: str, timeout_s: float) -> Any:
    if not allowed_url(url):
        raise CatalogError(f"URL refusee (https requis, ou 127.0.0.1 / localhost) : {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout_s) as response:
        if response.status != 200:
            raise CatalogError(f"HTTP {response.status}")
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise CatalogError("manifeste trop gros (plus de 5 Mo)")
    try:
        return json.loads(raw.decode("utf-8"))
    except ValueError as err:
        raise CatalogError(f"JSON invalide : {err}") from err


class Catalog:
    """Etat du catalogue en memoire, adosse a un cache disque optionnel. Sûr entre threads."""

    def __init__(self, url: str, cache_path: Path | None, timeout_s: float = 10):
        self.url = url
        self.cache_path = cache_path
        self.timeout_s = timeout_s
        self._lock = threading.Lock()  # protege l'etat lu par les routes
        self._refresh_lock = threading.Lock()  # un seul telechargement a la fois
        self._models: list[dict] = []
        self._fetched_at: float | None = None
        self._stale = True
        self._last_error: str | None = None

    @property
    def models(self) -> list[dict]:
        with self._lock:
            return list(self._models)

    @property
    def fetched_at(self) -> float | None:
        with self._lock:
            return self._fetched_at

    @property
    def stale(self) -> bool:
        with self._lock:
            return self._stale

    @property
    def last_error(self) -> str | None:
        with self._lock:
            return self._last_error

    def snapshot(self) -> dict:
        """Etat complete lu d'un seul coup : models, fetched_at, stale, error."""
        with self._lock:
            return {
                "models": list(self._models),
                "fetched_at": self._fetched_at,
                "stale": self._stale,
                "error": self._last_error,
            }

    def get(self, model_id: str) -> dict | None:
        for entry in self.models:
            if entry["id"] == model_id:
                return entry
        return None

    def refresh(self) -> bool:
        """Telecharge le manifeste. Rend True si l'etat a ete remplace. Ne leve jamais."""
        with self._refresh_lock:
            try:
                manifest = _download(self.url, self.timeout_s)
                if not _schema_ok(manifest):
                    raise CatalogError("schema different de 1, ou manifeste inattendu")
                models = validate(manifest)
            except Exception as err:
                self._fail(str(err) or type(err).__name__)
                return False
            fetched_at = time.time()
            with self._lock:
                self._models = models
                self._fetched_at = fetched_at
                self._stale = False
                self._last_error = None
            self._write_cache(manifest, fetched_at)
            return True

    def load_cache(self) -> bool:
        """Charge le cache disque. Rend False sans lever si absent ou illisible. Reste `stale`."""
        try:
            cached = self._read_cache()
        except CatalogError as err:
            with self._lock:
                self._stale = True
                self._last_error = str(err)
            return False
        if cached is None:
            return False
        models, fetched_at = cached
        with self._lock:
            self._models = models
            self._fetched_at = fetched_at
            self._stale = True
            self._last_error = None
        return True

    def _fail(self, message: str) -> None:
        with self._lock:
            never_loaded = self._fetched_at is None
        if never_loaded:
            try:
                cached = self._read_cache()
            except CatalogError:
                cached = None
            if cached is not None:
                with self._lock:
                    if self._fetched_at is None:
                        self._models, self._fetched_at = cached
        with self._lock:
            self._stale = True
            self._last_error = message

    def _read_cache(self) -> tuple[list[dict], float] | None:
        """(modeles, fetched_at) du cache ; None s'il n'existe pas ; CatalogError s'il est illisible."""
        if self.cache_path is None or not self.cache_path.exists():
            return None
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as err:
            raise CatalogError(f"cache illisible : {err}") from err
        if not isinstance(data, dict) or not _is_number(data.get("fetched_at")):
            raise CatalogError("cache illisible : format inattendu")
        if not _schema_ok(data.get("manifest")):
            raise CatalogError("cache illisible : schema different de 1")
        return validate(data["manifest"]), float(data["fetched_at"])

    def _write_cache(self, manifest: dict, fetched_at: float) -> None:
        if self.cache_path is None:
            return
        payload = json.dumps({"fetched_at": fetched_at, "manifest": manifest}, ensure_ascii=False)
        tmp = self.cache_path.with_name(self.cache_path.name + ".tmp")
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(payload, encoding="utf-8")
            os.replace(tmp, self.cache_path)
        except OSError:
            # Le cache est une commodite : son echec ne fait pas echouer un telechargement reussi.
            return
