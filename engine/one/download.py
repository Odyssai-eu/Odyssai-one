"""Downloading a model's files into `models_dir`. Standard library only.

One download at a time. Files arrive in `<id>.partial/`, which becomes `<id>` once all
are verified (size and sha256). Resume via `Range` for interrupted files.

`start` returns without hashing anything: the space check is based on sizes only, then the
thread verifies the files already present (state `verifying`), and only switches to `running` at the first
file to
download. No exception escapes the thread: every failure ends in the `error` state, and a cancellation in
the `cancelled` state.

The engine uses it for synchronization from the master (`sync_replica`). The options of `start` carry what
varies: the URL of each file, the opening of the request (signature), the origin written at the end, the
number
of retries on network error, and the installed folder to reuse (`reuse`).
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

# `sha256_file`, `HashCancelled` and `ORIGIN_NAME` live in `models`. The origin documents the
# download, without trust.
from one.models import ORIGIN_NAME, HashCancelled, sha256_file

# Free space kept in addition to the remaining bytes: the disk must never drop to zero.
MARGIN_BYTES = 2 * 1024**3
PARTIAL_SUFFIX = ".partial"
# Maximum wait between two retries on network error.
RETRY_CAP_S = 30
USER_AGENT = "odyssai-one"
# Only these local machines can be reached over http (tests and development).
LOCAL_HOSTS = ("127.0.0.1", "localhost")


class NotEnoughDisk(Exception):
    """Not enough space. `needed_bytes` = remaining bytes + margin; `free_bytes` = free space."""

    def __init__(self, needed_bytes: int, free_bytes: int):
        super().__init__(f"insufficient disk space: {needed_bytes} B required, {free_bytes} B free")
        self.needed_bytes = needed_bytes
        self.free_bytes = free_bytes


class DownloadBusy(Exception):
    """A download is already running. Returned as 409."""


class _Halt(Exception):
    """Halt of a download. `message` None: cancellation; otherwise error (the message names the file)."""

    def __init__(self, message: str | None):
        super().__init__(message or "annule")
        self.message = message


class _Network(_Halt):
    """Network drop mid-file: a retry (resume via `Range`) is possible."""


@dataclass(frozen=True)
class _Source:
    """What distinguishes an opening: file URLs, request, origin, retries."""

    url_for: Callable[[dict, str], str]
    open_url: Callable[[str, dict, float], Any] | None
    origin: dict | None
    retries: int


def allowed_url(url: str) -> bool:
    """True for https, and for http to a local machine only (tests and development)."""
    parts = urlsplit(url)
    if parts.scheme == "https":
        return True
    return parts.scheme == "http" and parts.hostname in LOCAL_HOSTS


def file_url(entry: dict, path: str) -> str:
    """URL of a file: `base_url` of the `url` source, followed by the path. Each segment is encoded."""
    source = entry["source"]
    if source.get("type") != "url":
        raise ValueError(f"unsupported source: {source.get('type')!r} (expected: url)")
    quoted = "/".join(quote(segment) for segment in path.split("/"))
    return f"{source['base_url'].rstrip('/')}/{quoted}"


def _size_of(path: Path) -> int:
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def _is_size(path: Path, size: int) -> bool:
    """True if `path` is a file of exactly `size` bytes. Does not read its content."""
    return path.is_file() and _size_of(path) == size


def _link(source: Path, dest: Path) -> bool:
    """Hard link from `source` to `dest` (same disk, no space used). False if impossible."""
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.unlink(missing_ok=True)
        os.link(source, dest)
    except OSError:
        return False
    return True


def _default_free(path: Path) -> int:
    """Free space of the filesystem holding `path` (or its nearest existing parent)."""
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    return shutil.disk_usage(probe).free


class Downloads:
    """Download manager. Single-threaded: one active at a time, states are protected."""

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
        # Base of the wait between two attempts: min(2 ** n * retry_base_s, RETRY_CAP_S).
        self.retry_base_s = retry_base_s
        # File hasher (verification and after download). None: `sha256_file`, interruptible
        # between two blocks. An injected hasher is only called between two files for cancellation.
        self.hasher = hasher
        self._free_bytes = free_bytes or _default_free
        # Called with the installed folder and the model entry, just before the `done` state.
        self._on_installed = on_installed
        self._lock = threading.Lock()
        self._states: dict[str, dict] = {}  # order = from oldest to most recent
        self._active: str | None = None  # id of the reserved or in-progress download
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None

    # --- API publique -----------------------------------------------------------------------

    @property
    def busy(self) -> bool:
        """True if a download is reserved or in progress, whatever its id."""
        with self._lock:
            return self._active is not None

    def set_models_dir(self, path: Path) -> None:
        """Changes the models folder, without restart. Raises `DownloadBusy` if a download is running.

        The check and the change happen under the same lock as `start`: no transfer can
        start in between. Subsequent transfers write to the new folder.
        """
        with self._lock:
            if self._active is not None:
                raise DownloadBusy(f"a download is already in progress: {self._active}")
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
        """Starts the download of `entry` (normalized entry). Returns the initial state, `verifying`.

        By default: URL of the `url` source (`file_url`), request opened by `urllib`, origin `url`,
        no retry. `open_url(url, headers, timeout)` returns the response: sync signs
        its requests there. With `open_url`, the `allowed_url` check is not applied (security comes from
        the caller). `retries`: retries on network error mid-file; a wrong fingerprint is then
        re-downloaded once from scratch.

        `reuse`: installed folder of the same id. Its files identical to the manifest are verified in the
        thread then linked (hard links) into `.partial`, without downloading. `reuse_only`: this folder
        contains nothing other than the manifest; if all its files are identical, nothing is written and
        the state goes directly to `done`.

        Raises `DownloadBusy` if a download is running, `NotEnoughDisk` if there is not enough space (checked
        on
        sizes, synchronously, without hashing). Nothing is created on disk in these cases.
        """
        model_id = entry["id"]
        source = _Source(url_for or file_url, open_url, origin, retries)
        with self._lock:
            if self._active is not None:
                raise DownloadBusy(f"a download is already in progress: {self._active}")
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
        """Requests the stop of the download in progress for `model_id`. False if nothing is running for
        it."""
        with self._lock:
            if self._active != model_id or self._cancel is None:
                return False
            self._cancel.set()
            return True

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(state) for state in self._states.values()]

    def wait(self, timeout: float) -> bool:
        """Waits for the current thread to finish, at most `timeout` s. True if nothing is running anymore."""
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def shutdown(self, timeout_s: float) -> None:
        """Cancels the download in progress, if any, and waits at most `timeout_s` s."""
        with self._lock:
            if self._active is not None and self._cancel is not None:
                self._cancel.set()
        self.wait(timeout_s)

    # --- planning (synchronous, on sizes only) ------------------------------------------------

    def _partial_dir(self, entry: dict) -> Path:
        return self.models_dir / (entry["id"] + PARTIAL_SUFFIX)

    def _plan(self, entry: dict, reuse: Path | None) -> None:
        """Space check. Reads no content: raises `NotEnoughDisk` if there is not enough space.

        A `.partial` file of size less than or equal to the expected size counts for its size;
        a larger file counts for zero (it will be deleted). A `reuse` file of the expected size
        counts for its size: it will be linked, with no new bytes if it is valid.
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
        # Nothing to write (everything is already there): no margin required, as before verification in the
        # thread.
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
        """sha256 fingerprint of `path`. Cancellation during hashing: `_Halt` with no message."""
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
            self._update(state, state="error", error=f"unexpected error: {err}")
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
            # Installed folder, identical and nothing else: nothing is written, nothing is downloaded.
            self._update(state, state="done", bytes_done=state["bytes_total"], error=None)
            return
        partial.mkdir(parents=True, exist_ok=True)
        valid = set(from_partial)
        for path in from_reuse:
            if _link(reuse / path, partial / path):
                valid.add(path)
            else:
                # Link impossible: the file is not counted, it will be downloaded.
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
        """Hashes the files already present, in manifest order. Returns (valid in `.partial`, valid
        in `reuse`). A `.partial` file of the right size but wrong content is deleted. Cancellation checked
        between two files (and between two blocks in the default hasher)."""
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
        """Download a file and verify it. Network interruption: resume, up to `source.retries`.

        Wrong fingerprint: without attempts (`retries` at 0), error; with attempts, the file restarts from
        zero
        once, then error.
        """
        path, size, sha256 = item["path"], item["size"], item["sha256"]
        if cancel.is_set():
            raise _Halt(None)
        url = source.url_for(entry, path)
        if source.open_url is None and not allowed_url(url):
            raise _Halt(f"{path}: URL refused (https required, or 127.0.0.1 / localhost)")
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
                raise _Halt(f"{path}: wrong sha256 fingerprint, file deleted")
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
        """One attempt: writes the rest of the file from disk. Returns when `size` is reached.

        Network interruption: raises `_Network` (the partial stays on disk). Other failures: `_Halt`.
        """
        offset = _size_of(dest)
        if offset >= size:
            # Too large, or the right size but invalid (otherwise skipped): start over from zero.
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
            raise _Network(f"{path}: network: {err}") from None
        with response:
            if response.status == 206:
                content_range = response.headers.get("Content-Range") or ""
                if not content_range.startswith(f"bytes {offset}-"):
                    dest.unlink(missing_ok=True)
                    self._count(state, counters, path, 0)
                    raise _Halt(f"{path}: resume refused (unexpected Content-Range)")
                mode = "ab"
            elif response.status == 200:
                # The server ignores `Range` (or there is none): the body starts over from zero.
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
                            raise _Halt(f"{path}: larger than expected ({size} B)")
                        out.write(block)
                        written += len(block)
                        self._count(state, counters, path, written)
            except (OSError, http.client.HTTPException) as err:
                raise _Network(f"{path}: download interrupted: {err}") from None
        if written != size:
            raise _Network(f"{path}: {written} B received out of {size} B (connection interrupted)")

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
            raise _Halt(f"{entry['id']}: move to {final} impossible: {err}") from None
        if self._on_installed is not None:
            try:
                self._on_installed(final, entry)
            except Exception as err:
                raise _Halt(f"{entry['id']}: recording trust impossible: {err}") from None
        self._update(state, state="done", bytes_done=state["bytes_total"], error=None)
