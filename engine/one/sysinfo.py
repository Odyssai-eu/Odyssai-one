"""Etat de la machine pour la route de statut : memoire et numero de build. Bibliotheque standard."""

from __future__ import annotations

import re
import subprocess
import time
from pathlib import Path

BUILD_FILE = Path(__file__).resolve().parents[2] / "BUILD"
MEMORY_TTL_S = 5.0
# Pages comptees comme utilisees : actives, verrouillees (wired) et compressees.
USED_PAGES = ("Pages active", "Pages wired down", "Pages occupied by compressor")

_cache: tuple[float, dict | None] = (0.0, None)


def build() -> str | None:
    """Numero de build du bundle (fichier BUILD pose par build_app.sh), None hors bundle."""
    try:
        return BUILD_FILE.read_text(encoding="utf-8").strip() or None
    except OSError:
        return None


def parse_vm_stat(text: str) -> int | None:
    """Octets utilises d'apres la sortie de `vm_stat`, None si elle n'est pas lisible."""
    size = re.search(r"page size of (\d+) bytes", text)
    if size is None:
        return None
    pages = 0
    for name in USED_PAGES:
        found = re.search(rf"^{re.escape(name)}:\s+(\d+)\.", text, re.MULTILINE)
        if found is None:
            return None
        pages += int(found.group(1))
    return pages * int(size.group(1))


def _run(command: list[str]) -> str:
    return subprocess.run(command, capture_output=True, text=True, timeout=2, check=True).stdout


def memory() -> dict | None:
    """{"total_bytes", "used_bytes"} de la machine, relu au plus toutes les 5 s ; None si illisible."""
    global _cache
    now = time.monotonic()
    if _cache[1] is not None and now - _cache[0] < MEMORY_TTL_S:
        return _cache[1]
    try:
        total = int(_run(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip())
        used = parse_vm_stat(_run(["/usr/bin/vm_stat"]))
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    if used is None:
        return None
    _cache = (now, {"total_bytes": total, "used_bytes": used})
    return _cache[1]
