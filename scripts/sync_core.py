#!/usr/bin/env python3
"""Copie le coeur moteur depuis un checkout d'OdyssAI-X vers engine/vendor/.

La source de verite du runner, des patches, des modules de modeles et du serveur
decision est OdyssAI-X (`scripts/`). Ce depot n'en garde qu'une copie figee, jamais
modifiee a la main : un correctif se fait dans OdyssAI-X puis se rapatrie ici.

    scripts/sync_core.py --from ~/Claude/code/odyssai-x     # copie + ecrit SOURCE.json
    scripts/sync_core.py --check                            # verifie les empreintes
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "engine" / "vendor"
SOURCE = VENDOR / "SOURCE.json"

# Chemins relatifs a <odyssai-x>/scripts. Un dossier est copie recursivement.
PATHS = ["runner.py", "loop_detect.py", "patches", "mlx_models", "decision"]
SKIP_DIRS = {"__pycache__", "tests", "bench", "ref-deepseek-v4"}
KEEP_SUFFIXES = {".py", ".txt", ".md", ".patch", ".json"}
KEEP_NAMES = {"NOTICE", "LICENSE-eikos"}


def wanted(path: Path) -> bool:
    if any(part in SKIP_DIRS for part in path.parts):
        return False
    return path.suffix in KEEP_SUFFIXES or path.name in KEEP_NAMES


def files_under(base: Path) -> list[Path]:
    out: list[Path] = []
    for rel in PATHS:
        src = base / rel
        if src.is_file():
            out.append(Path(rel))
        elif src.is_dir():
            out.extend(
                p.relative_to(base)
                for p in sorted(src.rglob("*"))
                if p.is_file() and wanted(p.relative_to(base))
            )
        else:
            raise SystemExit(f"introuvable dans la source : {src}")
    return out


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sync(source_repo: Path) -> int:
    base = source_repo / "scripts"
    commit = subprocess.run(
        ["git", "-C", str(source_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", str(source_repo), "status", "--porcelain", "--", "scripts"],
        capture_output=True,
        text=True,
    ).stdout.strip()
    if dirty:
        raise SystemExit("la source a des modifications non commitees dans scripts/ : commit d'abord")
    if VENDOR.exists():
        shutil.rmtree(VENDOR)
    digests: dict[str, str] = {}
    for rel in files_under(base):
        dst = VENDOR / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / rel, dst)
        digests[rel.as_posix()] = sha256(dst)
    SOURCE.write_text(
        json.dumps({"repo": "Odyssai-eu/OdyssAI-X", "commit": commit, "files": digests}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"OK -> {len(digests)} fichiers depuis OdyssAI-X@{commit[:7]}")
    return 0


def check() -> int:
    if not SOURCE.exists():
        print("engine/vendor/SOURCE.json absent")
        return 1
    recorded = json.loads(SOURCE.read_text(encoding="utf-8"))["files"]
    present = {
        p.relative_to(VENDOR).as_posix()
        for p in VENDOR.rglob("*")
        if p.is_file() and p != SOURCE and "__pycache__" not in p.parts
    }
    bad = [rel for rel, digest in recorded.items() if rel not in present or sha256(VENDOR / rel) != digest]
    extra = sorted(present - set(recorded))
    for rel in bad:
        print(f"modifie ou absent : {rel}")
    for rel in extra:
        print(f"fichier en trop : {rel}")
    return 1 if bad or extra else 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="source", type=Path, help="checkout d'OdyssAI-X")
    parser.add_argument("--check", action="store_true", help="verifie engine/vendor/ contre SOURCE.json")
    args = parser.parse_args()
    if args.check:
        return check()
    if not args.source:
        parser.error("--from ou --check")
    return sync(args.source.expanduser().resolve())


if __name__ == "__main__":
    sys.exit(main())
