#!/usr/bin/env python3
"""Fake `dns-sd` for the `one.discovery` tests. Launch it via a `#!/bin/sh` script that does `exec`.

Environment variable `FAKE_DNS_SD_DIR`: state folder, where everything is written.
  -R <name> <type> <domain> <port> <txt...> : writes `announce.json` (pid and arguments), then sleeps.
  -B <type> <domain>                         : emits the real header lines, then replays
                                                `browse.txt` (a `sleep <s>` directive is possible) and follows
                                                the file: lines added during execution
                                                are emitted.
  -L <name> <type> <domain>                   : emits `resolve-<sanitized name>.txt` if it exists, then
  follows it
                                                like `browse.txt`: lines added during execution
                                                are emitted. Does not terminate: it runs until it is killed.
Each invocation creates `pids/<R|B|L>-<pid>`, so that tests can check that no process survives.
"""

import json
import os
import re
import sys
import time
from pathlib import Path

HEADER_BROWSE = [
    "Browsing for _odyssai-one._tcp.local\n",
    "DATE: ---Fri 27 Nov 2026---\n",
    "22:17:59.804  ...STARTING...\n",
    "Timestamp     A/R    Flags  if Domain               Service Type         Instance Name\n",
]


def state_dir() -> Path:
    return Path(os.environ["FAKE_DNS_SD_DIR"])


def resolve_file_name(name: str) -> str:
    """Resolution file for a name: characters outside `[A-Za-z0-9_-]` replaced by `_`."""
    return "resolve-" + re.sub(r"[^A-Za-z0-9_-]", "_", name) + ".txt"


def note_pid(kind: str) -> None:
    """Creates `pids/<kind>-<pid>`: the kind is in the name, so nothing to read during a write."""
    folder = state_dir() / "pids"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{kind}-{os.getpid()}").touch()


def sleep_forever() -> None:
    while True:
        time.sleep(0.5)


def run_register(args: list[str]) -> None:
    note_pid("R")
    payload = {"pid": os.getpid(), "args": args}
    (state_dir() / "announce.json").write_text(json.dumps(payload), encoding="utf-8")
    sleep_forever()


def run_browse() -> None:
    note_pid("B")
    for line in HEADER_BROWSE:
        sys.stdout.write(line)
    sys.stdout.flush()
    path = state_dir() / "browse.txt"
    position = 0
    pending = b""
    while True:
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(position)
                data = handle.read()
            position += len(data)
            pending += data
            while b"\n" in pending:
                raw, pending = pending.split(b"\n", 1)
                emit_browse_line(raw.decode("utf-8").rstrip("\r"))
        time.sleep(0.02)


def emit_browse_line(line: str) -> None:
    if line.startswith("sleep "):
        time.sleep(float(line.split()[1]))
        return
    if line.strip():
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def run_resolve(name: str) -> None:
    """Follows the resolution file: its existing content then everything added to it, endlessly."""
    note_pid("L")
    path = state_dir() / resolve_file_name(name)
    position = 0
    while True:
        if path.exists():
            with path.open("rb") as handle:
                handle.seek(position)
                data = handle.read()
            if data:
                position += len(data)
                sys.stdout.write(data.decode("utf-8"))
                sys.stdout.flush()
        time.sleep(0.02)


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        return 2
    mode = argv[1]
    if mode == "-R":
        run_register(argv[1:])
    elif mode == "-B":
        run_browse()
    elif mode == "-L" and len(argv) >= 3:
        run_resolve(argv[2])
    else:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
