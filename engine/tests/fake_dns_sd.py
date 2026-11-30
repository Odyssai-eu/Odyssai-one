#!/usr/bin/env python3
"""Faux `dns-sd` pour les tests de `one.discovery`. Lance-le par un script `#!/bin/sh` qui fait `exec`.

Variable d'environnement `FAKE_DNS_SD_DIR` : dossier d'etat, ou tout est ecrit.
  -R <nom> <type> <domaine> <port> <txt...> : ecrit `announce.json` (pid et arguments), puis dort.
  -B <type> <domaine>                         : emet les lignes d'en-tete reelles, puis rejoue
                                                `browse.txt` (directive `sleep <s>` possible) et suit
                                                le fichier : les lignes ajoutees pendant l'execution
                                                sont emises.
  -L <nom> <type> <domaine>                   : emet `resolve-<nom nettoye>.txt` s'il existe, puis le suit
                                                comme `browse.txt` : les lignes ajoutees pendant l'execution
                                                sont emises. Ne se termine pas : il tourne jusqu'a sa mort.
Chaque invocation cree `pids/<R|B|L>-<pid>`, pour que les tests verifient qu'aucun processus ne survit.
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
    """Fichier de resolution d'un nom : caracteres hors `[A-Za-z0-9_-]` remplaces par `_`."""
    return "resolve-" + re.sub(r"[^A-Za-z0-9_-]", "_", name) + ".txt"


def note_pid(kind: str) -> None:
    """Cree `pids/<genre>-<pid>` : le genre est dans le nom, donc rien a lire pendant une ecriture."""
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
    """Suit le fichier de resolution : son contenu existant puis tout ce qui y est ajoute, sans fin."""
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
