"""Replica side of synchronization: read a master's manifest, receive the model.

The master serves a model (`sync_master.py`, signed `/cluster/model/*` routes). This module receives it: it
reads
the manifest, then hands the files to the engine in `download.py` (resume, fingerprints, disk, cancellation),
signing each request with the cluster secret. Standard library only. No network anywhere other than
to the master being called.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import quote

from one import sync_master
from one.cluster_auth import signed_request
from one.download import Downloads, NotEnoughDisk

# Retries on network drop, per file (in addition to the initial attempt).
RETRIES = 5
# Size cap for a manifest.
MAX_MANIFEST = 5 * 1024 * 1024
_HEX64 = re.compile(r"[0-9a-fA-F]{64}")
# `host:port` or `[IPv6 address]:port`, as the server builds it.
_MASTER_RE = re.compile(r"(?:\[[0-9A-Fa-f:.]+\]|[A-Za-z0-9.\-]+):[0-9]{1,5}")

IDLE: dict[str, Any] = {"id": None, "state": "idle", "bytes_done": 0, "bytes_total": 0, "error": None}


class SyncError(Exception):
    """Synchronization impossible: invalid manifest, master unreachable or refusing. Returned as 502."""


def _safe_rel(path: object, max_segments: int | None = None) -> bool:
    """Safe relative path, with `/`. No `..`, no empty segment, no `\\`, no absolute path."""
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
    """Model identifier: safe relative path of at most two segments (`folder` or `publisher/folder`)."""
    return _safe_rel(model_id, 2)


def _checked_manifest(data: object, model_id: str) -> dict:
    if not isinstance(data, dict) or data.get("id") != model_id:
        raise SyncError("manifest: identifier differs from the one requested")
    files = data.get("files")
    if not isinstance(files, list) or not files:
        raise SyncError("manifest: file list empty or missing")
    seen: set[str] = set()
    checked: list[dict] = []
    for item in files:
        if not isinstance(item, dict):
            raise SyncError("manifest: invalid file entry")
        path, size, digest = item.get("path"), item.get("size"), item.get("sha256")
        if not _safe_rel(path):
            raise SyncError(f"manifest: rejected path: {path!r}")
        if path in seen:
            raise SyncError(f"manifest: duplicate path: {path}")
        if type(size) is not int or size < 0:
            raise SyncError(f"manifest: invalid size for {path}")
        if not isinstance(digest, str) or _HEX64.fullmatch(digest) is None:
            raise SyncError(f"manifest: invalid sha256 for {path}")
        seen.add(path)
        checked.append({"path": path, "size": size, "sha256": digest.lower()})
    return {"id": model_id, "files": checked, "total_bytes": sum(item["size"] for item in checked)}


def fetch_manifest(master: str, secret: str, model_id: str, timeout_s: float = 10) -> dict:
    """Manifest of `model_id` on the master `host:port`, signed request. Raises `SyncError` if invalid."""
    if not valid_model_id(model_id):
        raise SyncError(f"invalid model identifier: {model_id!r}")
    if _MASTER_RE.fullmatch(master) is None:
        raise SyncError("master: host:port form expected")
    url = f"http://{master}/cluster/model/manifest?id={quote(model_id, safe='')}"
    try:
        with urllib.request.urlopen(signed_request(secret, "GET", url), timeout=timeout_s) as resp:
            raw = resp.read(MAX_MANIFEST + 1)
    except urllib.error.HTTPError as err:
        raise SyncError(f"manifest refused by the master (HTTP {err.code})") from None
    except (OSError, http.client.HTTPException) as err:
        raise SyncError(f"master unreachable: {err}") from None
    if len(raw) > MAX_MANIFEST:
        raise SyncError("manifest too large")
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise SyncError("unreadable manifest") from None
    return _checked_manifest(data, model_id)


def entry_from_manifest(manifest: dict) -> dict:
    """Entry in the `Downloads` format (id, files, size_bytes) from a verified manifest."""
    return {
        "id": manifest["id"],
        "files": [dict(item) for item in manifest["files"]],
        "size_bytes": manifest["total_bytes"],
    }


def _nothing_extra(folder: Path, entry: dict) -> bool:
    """True if `folder` contains only the manifest's files. Listing only: nothing is read or hashed."""
    return set(sync_master.model_files(folder)) == {item["path"] for item in entry["files"]}


def _signed_opener(secret: str) -> Callable[[str, dict, float], Any]:
    """Opening file requests: each request is signed at send time."""

    def open_url(url: str, headers: dict, timeout: float) -> Any:
        request = signed_request(secret, "GET", url)
        for name, value in headers.items():
            request.add_header(name, value)
        return urllib.request.urlopen(request, timeout=timeout)

    return open_url


class Puller:
    """Receives a model from the master. One `pull` at a time; the transfer goes through `downloads`
    (shared)."""

    def __init__(self, downloads: Downloads, secret: Callable[[], str | None]):
        self.downloads = downloads
        self._secret = secret
        self._pull_lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._model_id: str | None = None
        # True: state taken from `downloads`. False: the last `pull` concluded without a transfer (up to date,
        # refused).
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
        """Receives `model_id` from the master `host:port`. Returns the state; checks and transfer run in
        the background (`verifying`, then `running` or `done`). No file is hashed here.

        Raises `SyncError` (no secret, invalid manifest, master unreachable) and `DownloadBusy`.
        Insufficient disk: `error` state with `error == "not_enough_disk"`, nothing is created.
        """
        secret = self._secret()
        if not secret:
            raise SyncError("no cluster secret: pairing required")
        if _MASTER_RE.fullmatch(master) is None:
            raise SyncError("master: expected host:port form")
        with self._pull_lock:
            manifest = fetch_manifest(master, secret, model_id)
            entry = entry_from_manifest(manifest)
            folder = self.downloads.models_dir / model_id
            # Installed folder: `Downloads` verifies its files in the thread and reuses identical ones.
            reuse = folder if folder.is_dir() and not folder.is_symlink() else None
            reuse_only = reuse is not None and _nothing_extra(folder, entry)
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
                    reuse=reuse,
                    reuse_only=reuse_only,
                )
            except NotEnoughDisk:
                return self._refuse_disk(model_id, entry)
            with self._state_lock:
                self._model_id, self._from_downloads = model_id, True
        return self.state()

    def _refuse_disk(self, model_id: str, entry: dict) -> dict:
        """State of a `pull` refused before any transfer: insufficient disk."""
        with self._state_lock:
            self._model_id, self._from_downloads = model_id, False
            self._own = {
                "id": model_id,
                "state": "error",
                "bytes_done": 0,
                "bytes_total": entry["size_bytes"],
                "error": "not_enough_disk",
            }
        return self.state()
