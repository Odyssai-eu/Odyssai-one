"""Modeles presents sur le disque et controle de taille avant chargement. Bibliotheque standard seule."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

RAM_FRACTION = 0.8


# Dossier d'un telechargement en cours ou interrompu (voir download.py) : jamais un modele.
PARTIAL_SUFFIX = ".partial"


def _visible(name: str) -> bool:
    return not name.startswith(".") and not name.endswith(PARTIAL_SUFFIX)


def folder_size(path: Path) -> int:
    """Somme des tailles de tous les fichiers sous `path`, recursivement, liens symboliques suivis."""
    total = 0
    seen: set[str] = set()
    for dirpath, dirnames, filenames in os.walk(path, followlinks=True):
        real = os.path.realpath(dirpath)
        if real in seen:
            dirnames[:] = []
            continue
        seen.add(real)
        for name in filenames:
            try:
                total += os.stat(os.path.join(dirpath, name)).st_size
            except OSError:
                # Lien casse ou fichier disparu pendant le parcours : il ne pese rien.
                continue
    return total


def _is_model_dir(folder: Path) -> bool:
    if not (folder / "config.json").is_file():
        return False
    return any(_visible(entry.name) and entry.is_file() for entry in folder.glob("*.safetensors"))


def _read_config(folder: Path) -> dict[str, Any]:
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _entry(folder: Path, model_id: str) -> dict:
    config = _read_config(folder)
    return {
        "id": model_id,
        "path": str(folder.resolve()),
        "size_bytes": folder_size(folder),
        "model_type": config.get("model_type"),
        "quantization": config.get("quantization"),
    }


def _subdirs(folder: Path) -> list[Path]:
    return sorted(
        (entry for entry in folder.iterdir() if _visible(entry.name) and entry.is_dir()),
        key=lambda entry: entry.name,
    )


def scan(models_dir: Path | str) -> list[dict]:
    """Liste les modeles de `models_dir`, cherches a deux niveaux : `<dossier>` et `<editeur>/<dossier>`."""
    root = Path(models_dir)
    if not root.is_dir():
        return []
    found: list[dict] = []
    for top in _subdirs(root):
        if _is_model_dir(top):
            found.append(_entry(top, top.name))
            continue
        for inner in _subdirs(top):
            if _is_model_dir(inner):
                found.append(_entry(inner, f"{top.name}/{inner.name}"))
    return sorted(found, key=lambda item: item["id"])


def ram_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def fits(size_bytes: int, ram_bytes: int) -> bool:
    return size_bytes <= RAM_FRACTION * ram_bytes


def resolve(models_dir: Path | str, ref: str) -> Path | None:
    """Chemin du modele designe par `ref` : son id dans la liste locale, sinon un dossier existant."""
    if not ref:
        return None
    for item in scan(models_dir):
        if item["id"] == ref:
            return Path(item["path"])
    candidate = Path(ref)
    if candidate.is_dir():
        return candidate
    return None
