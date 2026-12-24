"""Bonjour discovery of the other Macs on the local network, via the system tool `dns-sd`.

No library: `/usr/bin/dns-sd` in a subprocess. The parsing functions are pure; the classes
`Advertiser` (advertising this Mac) and `Browser` (list of peers) manage their processes and threads.
The format read is the one of `dns-sd` on macOS; the tests replay it via a fake `dns-sd`.
"""

from __future__ import annotations

import hashlib
import re
import socket
import subprocess
import threading

SERVICE = "_odyssai-one._tcp"
DNS_SD = "/usr/bin/dns-sd"
DOMAIN = "local"
STOP_GRACE_S = 2

# `Add`/`Rmv` line of `dns-sd -B`: time, action, flags, interface, domain, type, then the instance name
# (everything after the type column, spaces and parentheses included).
# The time is right-aligned: before 10 o'clock the line starts with a space (` 0:29:42.406`).
_BROWSE_RE = re.compile(r"^\s*\S+\s+(Add|Rmv)\s+\d+\s+(\d+)\s+\S+\s+\S+\s+(.*?)\s*$")
# `can be reached at` line of `dns-sd -L`: host followed by the port, then `(interface N)`.
_REACH_RE = re.compile(r"can be reached at (\S+):(\d+) ")
# TXT separator: a space not preceded by a backslash.
_TXT_SEP_RE = re.compile(r"(?<!\\) +")


def parse_browse_line(line: str) -> tuple[str, str, str] | None:
    """(`add`|`rmv`, interface, instance name) for an `Add`/`Rmv` line; None for any other line."""
    match = _BROWSE_RE.match(line.rstrip("\r\n"))
    if match is None:
        return None
    action, interface, name = match.groups()
    return action.lower(), interface, name


def _parse_txt(line: str) -> dict[str, str]:
    txt: dict[str, str] = {}
    for token in _TXT_SEP_RE.split(line.strip()):
        if not token:
            continue
        key, _, value = token.partition("=")
        txt[key] = value.replace("\\ ", " ")
    return txt


def _reach_entry(line: str) -> dict | None:
    """Entry `{host, port, txt}` (TXT still empty) for a `can be reached at` line; None otherwise."""
    match = _REACH_RE.search(line)
    if match is None:
        return None
    host, port = match.group(1), int(match.group(2))
    return {"host": host.removesuffix("."), "port": port, "txt": {}}


class _BlockReader:
    """Splits the output of `dns-sd -L` into blocks, line by line.

    A block = a `can be reached at` line, then the line that completes it: the TXT line (indented by one
    space), or any other line, which gives an empty TXT. The block is only returned when that line
    arrives. A `can be reached at` line followed by another `can be reached at` is a block with an empty TXT,
    and the second line opens the next block (it is not lost).
    """

    def __init__(self) -> None:
        self._wait_delay: dict | None = None

    def pending_items(self) -> dict | None:
        """Block whose completing line has not been read yet, or None."""
        return self._wait_delay

    def give(self, line: str) -> dict | None:
        """Feeds a line; returns the block it completes, or None."""
        line = line.rstrip("\r\n")
        rendered = None
        if self._wait_delay is not None:
            rendered = self._wait_delay
            self._wait_delay = None
            if line.startswith(" "):
                rendered["txt"] = _parse_txt(line)
                return rendered
            # No TXT line: complete block, empty TXT. The current line is processed below.
        entry = _reach_entry(line)
        if entry is not None:
            self._wait_delay = entry
        return rendered


def parse_resolve_block(lines: list[str]) -> dict | None:
    """First resolution of the output of `dns-sd -L`: host, port, TXT. None if none.

    The TXT line is the line that follows `can be reached at`, indented by one space. Absent: empty TXT.
    A `can be reached at` on the last line of the list counts with an empty TXT.
    """
    reader = _BlockReader()
    for line in lines:
        block = reader.give(line)
        if block is not None:
            return block
    return reader.pending_items()


def ipv4_host(host: str) -> str:
    """IPv4 address of the peer `host`, or `host` as is if it has none.

    A Bonjour name (`X.local`) carries about ten IPv6 addresses before its IPv4, and the server only listens
    on IPv4: via the name, each IPv6 address is refused after a second (8 s measured on 2026-11-30,
    for a probe that gives up at 3 s). Every call to a peer therefore goes through this address.
    """
    try:
        found = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return host
    return found[0][4][0] if found else host


def txt_args(txt: dict) -> list[str]:
    """`k=v` arguments for the `dns-sd -R` command line, keys sorted. None value: empty."""
    return [f"{key}={'' if txt[key] is None else txt[key]}" for key in sorted(txt)]


def cluster_tag(secret: str | None) -> str:
    """First eight hexadecimal characters of the SHA-256 of the secret. Empty without a secret."""
    if not secret:
        return ""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:8]


def _close(tube) -> None:
    """Closes a subprocess pipe. No effect if it is absent, already closed or broken."""
    if tube is None:
        return
    try:
        tube.close()
    except (OSError, ValueError):
        pass


def _stop_process(proc: subprocess.Popen[str]) -> None:
    """Terminates a process: `terminate`, two seconds, then `kill`. Always waited for (no zombie)."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Advertiser:
    """Advertises this Mac via `dns-sd -R`. One process per advertisement; stopping removes it from the
    network."""

    def __init__(self, name: str, port: int, txt: dict, dns_sd: str = DNS_SD):
        self.name = name
        self.port = port
        self.txt = dict(txt)
        self.dns_sd = dns_sd
        self.error: str | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._running = False

    @property
    def alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _command(self) -> list[str]:
        return [self.dns_sd, "-R", self.name, SERVICE, DOMAIN, str(self.port), *txt_args(self.txt)]

    def start(self) -> None:
        """Starts the advertisement. No effect if it is already running. `dns-sd` missing: `error`, nothing
        raised."""
        with self._lock:
            self._running = True
            if self._proc is not None and self._proc.poll() is None:
                return
            self._spawn()

    def _spawn(self) -> None:
        """Starts the advertisement process. To be called under `_lock`."""
        try:
            self._proc = subprocess.Popen(
                self._command(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as err:
            self._proc = None
            self.error = f"dns-sd not found or cannot be launched: {err}"

    def stop(self) -> None:
        """Removes the advertisement: terminates the process. No effect if nothing is running."""
        with self._lock:
            self._running = False
            if self._proc is not None:
                _stop_process(self._proc)
                self._proc = None

    def update(self, txt: dict) -> None:
        """New TXT. If the advertisement is running and the TXT changes, restart with the new TXT."""
        with self._lock:
            new = dict(txt)
            if new == self.txt:
                return
            self.txt = new
            if not self._running:
                return
            if self._proc is not None:
                _stop_process(self._proc)
                self._proc = None
            self._spawn()


class _Resolution:
    """A resolution in progress: its `dns-sd -L` process, and the name it resolves."""

    def __init__(self, name: str):
        self.name = name
        self.proc: subprocess.Popen[str] | None = None
        self.cancelled = False


class Browser:
    """Lists advertised peers. A peer = an instance name, present as long as an interface advertises it.

    A peer's resolution stays open as long as it is advertised: each complete `dns-sd -L` block replaces
    its entry (host, port, TXT), so a changed TXT is re-read. `resolve_timeout_s` is kept for
    callers but has no effect: nothing cuts the resolution on a timeout anymore.
    """

    def __init__(
        self,
        own_name: str | None = None,
        dns_sd: str = DNS_SD,
        resolve_timeout_s: float = 3.0,
    ):
        self.own_name = own_name
        self.dns_sd = dns_sd
        self.resolve_timeout_s = resolve_timeout_s
        self.error: str | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._counts: dict[str, int] = {}
        self._resolutions: set[_Resolution] = set()
        self._peers: dict[str, dict] = {}
        self._stopped = False
        self._resolve_threads: list[threading.Thread] = []

    def start(self) -> None:
        """Starts the browse and its reader thread. `dns-sd` missing: `error`, `peers()` stays empty."""
        try:
            proc = subprocess.Popen(
                [self.dns_sd, "-B", SERVICE, DOMAIN],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as err:
            self.error = f"dns-sd not found or cannot be launched: {err}"
            return
        with self._lock:
            self._proc = proc
        self._thread = threading.Thread(target=self._read_browse, args=(proc,), daemon=True)
        self._thread.start()

    def peers(self) -> list[dict]:
        """Resolved peers, sorted by name, without `own_name`. A peer seen but not resolved does not
        appear."""
        with self._lock:
            return [dict(self._peers[name]) for name in sorted(self._peers) if name != self.own_name]

    def _read_browse(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                parsed = parse_browse_line(line)
                if parsed is None:
                    continue
                action, _interface, name = parsed
                if action == "add":
                    self._add(name)
                else:
                    self._remove(name)
        finally:
            _close(proc.stdout)  # the reader owns its pipe: it closes it at EOF

    def _add(self, name: str) -> None:
        with self._lock:
            if self._stopped:
                return
            count = self._counts.get(name, 0) + 1
            self._counts[name] = count
            if count != 1 or name == self.own_name:
                return
            resolution = _Resolution(name)
            self._resolutions.add(resolution)
        thread = threading.Thread(target=self._resolve, args=(resolution,), daemon=True)
        with self._lock:
            self._resolve_threads = [t for t in self._resolve_threads if t.is_alive()] + [thread]
        thread.start()

    def _remove(self, name: str) -> None:
        with self._lock:
            count = self._counts.get(name, 0)
            if count == 0:
                return
            if count > 1:
                self._counts[name] = count - 1
                return
            del self._counts[name]
            self._peers.pop(name, None)
            for resolution in [r for r in self._resolutions if r.name == name]:
                resolution.cancelled = True
                self._resolutions.discard(resolution)
                if resolution.proc is not None:
                    _stop_process(resolution.proc)

    def _resolve(self, resolution: _Resolution) -> None:
        """Runs `dns-sd -L` for a name and reads its blocks until it ends.

        The process lives as long as the peer is advertised: `_remove` or `stop` kill it, which ends the
        read. This thread owns its pipe: it closes it on exit.
        """
        with self._lock:
            if self._stopped or resolution.cancelled:
                self._resolutions.discard(resolution)
                return
            try:
                proc = subprocess.Popen(
                    [self.dns_sd, "-L", resolution.name, SERVICE, DOMAIN],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            except OSError as err:
                self.error = f"dns-sd not found or cannot be launched: {err}"
                self._resolutions.discard(resolution)
                return
            resolution.proc = proc
        assert proc.stdout is not None
        reader = _BlockReader()
        try:
            for line in proc.stdout:
                block = reader.give(line)
                if block is not None:
                    self._publish(resolution, block)
        finally:
            _close(proc.stdout)  # the thread owns its pipe: it closes it on exit
            _stop_process(proc)  # no effect if the process has already exited; avoids the zombie
            with self._lock:
                self._resolutions.discard(resolution)

    def _publish(self, resolution: _Resolution, block: dict) -> None:
        """Replaces the peer entry with this complete block, unless the resolution is cancelled or the peer
        left."""
        with self._lock:
            if resolution.cancelled or self._stopped:
                return
            if self._counts.get(resolution.name, 0) > 0:
                self._peers[resolution.name] = {"name": resolution.name, **block}

    def stop(self) -> None:
        """Stops discovery and any resolution in progress. No `dns-sd` process survives."""
        with self._lock:
            self._stopped = True
            proc = self._proc
            self._proc = None
            resolutions = list(self._resolutions)
            self._resolutions.clear()
            threads = list(self._resolve_threads)
            self._resolve_threads.clear()
        for resolution in resolutions:
            resolution.cancelled = True
            if resolution.proc is not None:
                _stop_process(resolution.proc)
        if proc is not None:
            _stop_process(proc)
        if self._thread is not None:
            self._thread.join(STOP_GRACE_S)
        for thread in threads:
            thread.join(STOP_GRACE_S)
