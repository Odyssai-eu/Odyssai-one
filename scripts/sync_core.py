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
import ast
import builtins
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

# La logique think d'OdyssAI-X vit dans `api.py`, qui ne se copie pas (c'est l'orchestrateur).
# Ces symboles et tout ce dont ils dependent au premier niveau du module en sont extraits
# vers `engine/vendor/think.py`. Un symbole renomme ou disparu fait echouer la synchro.
THINK_SOURCE = "api.py"
THINK_TARGET = "think.py"
THINK_SEEDS = [
    "_model_think_markers",
    "_model_think_strips",
    "_seed_in_think",
    "_map_reasoning_effort",
    "_default_reasoning_effort",
    "_model_auto_opens_think",
    "_model_ignores_enable_thinking_flag",
    "_should_filter_think",
    "_split_think_stream",
    "_flush_think_stream",
    "_thinking_from_aliases",
    "_effort_from_aliases",
]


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


def _bound_names(node: ast.stmt) -> list[str]:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [node.name]
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def extract_think(api_source: str) -> str:
    """Le module `think.py` : les symboles de THINK_SEEDS et leur fermeture, dans l'ordre de la source."""
    tree = ast.parse(api_source)
    lines = api_source.splitlines()
    defs: dict[str, ast.stmt] = {}
    imports: dict[str, ast.stmt] = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                imports[(alias.asname or alias.name).split(".")[0]] = node
        for name in _bound_names(node):
            defs[name] = node
    missing = [name for name in THINK_SEEDS if name not in defs]
    if missing:
        raise SystemExit(f"symboles think introuvables dans {THINK_SOURCE} : {', '.join(missing)}")
    kept: dict[int, ast.stmt] = {}
    needed_imports: dict[int, ast.stmt] = {}
    todo = list(THINK_SEEDS)
    while todo:
        node = defs[todo.pop()]
        if node.lineno in kept:
            continue
        kept[node.lineno] = node
        for sub in ast.walk(node):
            if not isinstance(sub, ast.Name):
                continue
            if sub.id in defs:
                todo.append(sub.id)
            elif sub.id in imports:
                needed_imports[imports[sub.id].lineno] = imports[sub.id]
    unresolved = sorted(
        {
            sub.id
            for node in kept.values()
            for sub in ast.walk(node)
            if isinstance(sub, ast.Name)
            and isinstance(sub.ctx, ast.Load)
            and sub.id not in defs
            and sub.id not in imports
            and not hasattr(builtins, sub.id)
            and sub.id not in _local_names(node)
        }
    )
    if unresolved:
        raise SystemExit(f"noms non resolus dans la logique think : {', '.join(unresolved)}")
    out = [
        '"""Logique think d\'OdyssAI-X, extraite de `scripts/api.py` par `scripts/sync_core.py`.',
        "",
        "Fichier GENERE : ne pas modifier. Un correctif se fait dans `api.py` puis se rapatrie.",
        '"""',
        "",
        "from __future__ import annotations",
        "",
    ]
    out += [ast.get_source_segment(api_source, node) or "" for _, node in sorted(needed_imports.items())]
    for lineno, node in sorted(kept.items()):
        start = lineno - 1
        if getattr(node, "decorator_list", None):
            start = min(d.lineno for d in node.decorator_list) - 1
        while start > 0 and lines[start - 1].lstrip().startswith("#"):
            start -= 1  # garde le commentaire colle au-dessus du symbole
        out += ["", ""] + lines[start : node.end_lineno]
    return "\n".join(out) + "\n"


def _local_names(node: ast.stmt) -> set[str]:
    """Noms lies a l'interieur d'un symbole : arguments, affectations, cibles de boucle."""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.arg):
            names.add(sub.arg)
        elif isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Store):
            names.add(sub.id)
        elif isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(sub.name)
    return names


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
    think = VENDOR / THINK_TARGET
    think.write_text(extract_think((base / THINK_SOURCE).read_text(encoding="utf-8")), encoding="utf-8")
    digests[THINK_TARGET] = sha256(think)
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
