"""Modeles presents sur le disque et controle de taille avant chargement. Bibliotheque standard seule."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from one import neutrino

RAM_FRACTION = 0.8


class HashCancelled(Exception):
    """Hachage interrompu par son événement d'annulation (voir `sha256_file`)."""


# Dossier d'un telechargement en cours ou interrompu (voir download.py) : jamais un modele.
PARTIAL_SUFFIX = ".partial"
# Origine ecrite a la fin d'un telechargement : empreintes de tous les fichiers du modele.
# Documentaire seulement : cette origine ne donne aucune confiance au code (voir `code_digest`).
ORIGIN_NAME = ".odyssai-one-origin.json"
# Configurations a la racine d'un modele. Un `auto_map` y fait charger du code Python (trust_remote_code),
# et leur contenu fait partie de l'empreinte du code.
CODE_CONFIG_FILES = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
)
# Dossier d'un drafter speculatif (MTP, DFlash, ...) : propriete du modele. Un `drafter/config.json`
# present = un drafter.
# Son code et ses configurations entrent dans l'empreinte et le test de code, comme ceux de la racine.
DRAFTER_DIR = "drafter"
# Tete MTP embarquee dans le modele lui-meme : avec `mtp_config` dans son config.json, le modele est son
# propre drafter (voir `drafter_dir`).
MTP_WEIGHTS = "mtp.safetensors"
# Marqueurs d'un modele d'embeddings (sentence-transformers) : `modules.json` a la racine, ou le
# `1_Pooling/config.json` seul (conversions sans `modules.json`). Un des deux suffit a reconnaitre.
MODULES_FILE = "modules.json"
POOLING_CONFIG = "1_Pooling/config.json"


# Familles stock dont le runner MLX ne decode pas un checkpoint compressed-tensors (FP8, ...) :
# il lit les poids comme des octets bruts. Un tel checkpoint est refuse au chargement
# (voir `compressed_tensors_refusal`).
NO_COMPRESSED_TENSORS = frozenset(
    {
        "qwen2",
        "qwen3",
        "qwen3_moe",
        "llama",
        "mistral",
        "mixtral",
        "gemma2",
        "gemma3",
        "gemma4",
        "phi3",
        "cohere",
    }
)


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
    # Recette Splash seule (`splash.json`, modele du Hub) : un modele que Splash sert sans poids locaux.
    if (folder / "splash.json").is_file() and not (folder / "config.json").is_file():
        return True
    # Neutrino-2 : poids `.weights` (pas de .safetensors), servis par le moteur fermion.
    if neutrino.is_neutrino(folder):
        return True
    if not (folder / "config.json").is_file():
        return False
    return any(_visible(entry.name) and entry.is_file() for entry in folder.glob("*.safetensors"))


def _read_config(folder: Path) -> dict[str, Any]:
    try:
        data = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _mlx_lm_package() -> Path | None:
    """Dossier du paquet mlx-lm de cet interpreteur (celui du runner texte), sans l'importer ; None sinon."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("mlx_lm")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _mlx_lm_table(package: Path, name: str) -> dict:
    """Table de renommage `name` de mlx-lm (`MODEL_REMAPPING`, ...), lue dans `utils.py` sans l'importer."""
    import ast

    try:
        tree = ast.parse((package / "utils.py").read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return {}
    for node in tree.body:
        targets = [t.id for t in getattr(node, "targets", ()) if isinstance(t, ast.Name)]
        if isinstance(node, ast.Assign) and name in targets:
            try:
                table = ast.literal_eval(node.value)
            except ValueError:
                return {}
            return table if isinstance(table, dict) else {}
    return {}


def mlx_lm_knows(path: Path | str, package: Path | None = None) -> bool:
    """Vrai si mlx-lm sait construire ce modele : `models/<model_type>.py`, apres sa table de renommage.

    `package` : dossier du paquet mlx-lm, par defaut celui de cet interpreteur. Sans paquet trouve ou sans
    `model_type` lisible, rend True : rien n'est presume, le runner dira lui-meme ce qu'il refuse.
    """
    config = _read_config(Path(path))
    model_type = config.get("model_type")
    package = package if package is not None else _mlx_lm_package()
    if package is None or not isinstance(model_type, str) or not model_type:
        return True
    # Meme ordre que `mlx_lm.utils._get_classes` : architecture d'abord, puis renommage du type.
    architectures = config.get("architectures") or ()
    if isinstance(architectures, str):
        architectures = (architectures,)
    by_architecture = _mlx_lm_table(package, "MODEL_ARCHITECTURE_REMAPPING")
    remapped = next(
        (by_architecture[(model_type, a)] for a in architectures if (model_type, a) in by_architecture), None
    )
    model_type = remapped or _mlx_lm_table(package, "MODEL_REMAPPING").get(model_type, model_type)
    return (package / "models" / f"{model_type}.py").is_file()


def is_vision(path: Path | str) -> bool:
    """Vrai si le `config.json` du dossier porte une cle `vision_config` dont la valeur est un objet.
    Ne leve jamais : un fichier absent ou illisible donne False."""
    return isinstance(_read_config(Path(path)).get("vision_config"), dict)


def drafter_dir(path: Path) -> Path | None:
    """Dossier du drafter du modele `path`, ou None.

    `<path>/drafter` si ce dossier contient un `config.json` (un drafter). Sinon, si le dossier porte
    `mtp.safetensors` ET un `mtp_config` (objet) dans son `config.json`, le modele est son propre
    brouillon : `path` lui-meme. Sinon None.
    """
    root = Path(path)
    folder = root / DRAFTER_DIR
    if (folder / "config.json").is_file():
        return folder
    if (root / MTP_WEIGHTS).is_file() and isinstance(_read_config(root).get("mtp_config"), dict):
        return root
    return None


def drafter_info(path: Path) -> dict | None:
    """None sans drafter, sinon `{"model_type": ...}` lu dans le `config.json` du drafter (None si illisible).

    Pour un modele qui est son propre brouillon, c'est le `config.json` du modele lui-meme."""
    folder = drafter_dir(path)
    if folder is None:
        return None
    return {"model_type": _read_config(folder).get("model_type")}


def sha256_file(path: Path, cancel: threading.Event | None = None) -> str:
    """Empreinte sha256 hexadecimale. `cancel` (optionnel) est lu entre deux blocs ; s'il est pose, leve
    `HashCancelled`."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            if cancel is not None and cancel.is_set():
                raise HashCancelled(str(path))
            digest.update(block)
    return digest.hexdigest()


def code_files(path: Path) -> list[str]:
    """Chemins relatifs (avec `/`) de tous les `*.py` du dossier, tries.

    Recursif. Dossiers et fichiers caches (nom commencant par `.`) ignores. Un lien vers un dossier est suivi,
    sauf s'il ramene a un dossier deja present sur le chemin courant : pas de boucle.
    """
    root = Path(path)
    found: list[str] = []

    def walk(folder: str, prefix: str, ancestors: frozenset[str]) -> None:
        try:
            with os.scandir(folder) as iterator:
                entries = sorted(iterator, key=lambda entry: entry.name)
        except OSError:
            return
        for entry in entries:
            if entry.name.startswith("."):
                continue
            try:
                is_dir, is_file = entry.is_dir(), entry.is_file()
            except OSError:
                continue
            if is_dir:
                real = os.path.realpath(entry.path)
                if real not in ancestors:
                    walk(entry.path, f"{prefix}{entry.name}/", ancestors | {real})
            elif is_file and entry.name.endswith(".py"):
                found.append(f"{prefix}{entry.name}")

    walk(str(root), "", frozenset({os.path.realpath(root)}))
    return sorted(found)


def _json_object(path: Path) -> dict | None:
    """Contenu de `path` si c'est un objet JSON lisible, sinon None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _config_paths(root: Path) -> list[Path]:
    """Configurations de code du modele : celles de la racine, puis celles de `drafter/`."""
    return [root / name for name in CODE_CONFIG_FILES] + [
        root / DRAFTER_DIR / name for name in CODE_CONFIG_FILES
    ]


def has_custom_code(path: Path) -> bool:
    """Vrai si le modele embarque du code Python : un `*.py` (drafter compris), ou un `auto_map` dans une
    configuration de code, a la racine ou dans `drafter/`."""
    root = Path(path)
    if code_files(root):
        return True
    return any(
        (data := _json_object(config)) is not None and "auto_map" in data for config in _config_paths(root)
    )


def code_digest(path: Path) -> str:
    """Empreinte du code d'un modele : sha256 hexadecimal de la liste triee `<chemin>\\t<sha256>` par fichier.

    Fichiers : tous les `*.py` (`code_files`) et les `CODE_CONFIG_FILES` presents a la racine, puis les
    memes configurations dans `drafter/` (cle `drafter/<nom>`). Changer un de ces fichiers change
    l'empreinte ; les poids, `mode.txt` et le reste n'y entrent pas. Sans `drafter/`, la liste est celle
    d'avant.
    Leve OSError si un fichier listé devient illisible.
    """
    root = Path(path)
    rows = [(rel, sha256_file(root / rel)) for rel in code_files(root)]
    rows += [(name, sha256_file(root / name)) for name in CODE_CONFIG_FILES if (root / name).is_file()]
    rows += [
        (f"{DRAFTER_DIR}/{name}", sha256_file(root / DRAFTER_DIR / name))
        for name in CODE_CONFIG_FILES
        if (root / DRAFTER_DIR / name).is_file()
    ]
    text = "".join(f"{rel}\t{digest}\n" for rel, digest in sorted(rows))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def is_embeddings(path: Path | str) -> bool:
    """Vrai si `path` est un modele d'embeddings : `modules.json` (fichier) a la racine, ou
    `1_Pooling/config.json` (fichier). Seule regle de reconnaissance."""
    root = Path(path)
    return (root / MODULES_FILE).is_file() or (root / POOLING_CONFIG).is_file()


def embeddings_refusal(path: Path | str) -> str | None:
    """Message de refus si un module de pooling cite par `modules.json` n'a pas son `config.json`, None sinon.

    Sans `modules.json`, ou illisible ou mal forme : None. Ne leve jamais.
    """
    root = Path(path)
    data = _json_list(root / MODULES_FILE)
    if data is None:
        return None
    for module in data:
        if not isinstance(module, dict):
            continue
        kind, rel = module.get("type"), module.get("path")
        if not isinstance(kind, str) or not kind.endswith(".Pooling") or not isinstance(rel, str):
            continue
        config = Path(rel) / "config.json"
        if not (root / config).is_file():
            return (
                "modèle d'embeddings incomplet : `"
                f"{config.as_posix()}` manque (le pooling y est décrit ; sans lui les vecteurs seraient faux)"
                " — prendre une conversion qui le contient"
            )
    return None


def _json_list(path: Path) -> list | None:
    """Contenu de `path` si c'est une liste JSON lisible, sinon None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) else None


def _entry(folder: Path, model_id: str, trusted: Callable[[Path], bool] | None) -> dict:
    config = _read_config(folder)
    custom = has_custom_code(folder)
    # Sans code, rien a approuver : de confiance. Avec code, seul le callback (le registre) decide.
    return {
        "id": model_id,
        "path": str(folder.resolve()),
        "size_bytes": folder_size(folder),
        "model_type": config.get("model_type"),
        "quantization": config.get("quantization"),
        "custom_code": custom,
        "trusted": (not custom) or (trusted is not None and bool(trusted(folder))),
        "drafter": drafter_info(folder),
        "vision": is_vision(folder),
        "kind": "embeddings" if is_embeddings(folder) else None,
    }


def _subdirs(folder: Path) -> list[Path]:
    return sorted(
        (entry for entry in folder.iterdir() if _visible(entry.name) and entry.is_dir()),
        key=lambda entry: entry.name,
    )


def scan(models_dir: Path | str, trusted: Callable[[Path], bool] | None = None) -> list[dict]:
    """Liste les modeles de `models_dir`, cherches a deux niveaux : `<dossier>` et `<editeur>/<dossier>`.

    `trusted(path)` dit si le code d'un modele avec code est approuve. Sans callback, tout modele avec
    code est non approuve. Un modele sans code est toujours de confiance (rien a approuver).
    """
    root = Path(models_dir)
    if not root.is_dir():
        return []
    found: list[dict] = []
    for top in _subdirs(root):
        if _is_model_dir(top):
            found.append(_entry(top, top.name, trusted))
            continue
        for inner in _subdirs(top):
            if _is_model_dir(inner):
                found.append(_entry(inner, f"{top.name}/{inner.name}", trusted))
    return sorted(found, key=lambda item: item["id"])


def ram_bytes() -> int:
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")


def fits(size_bytes: int, ram_bytes: int) -> bool:
    return size_bytes <= RAM_FRACTION * ram_bytes


def compressed_tensors_refusal(folder: Path) -> str | None:
    """Message de refus si le modele de `folder` est un checkpoint compressed-tensors d'une famille de
    `NO_COMPRESSED_TENSORS`, None sinon. Ne leve jamais : un `quantization_config` ou un `model_type` mal
    formes ne refusent rien (la liste locale les affiche tels quels).
    """
    config = _read_config(Path(folder))
    quant = config.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "compressed-tensors":
        return None
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in NO_COMPRESSED_TENSORS:
        return None
    return (
        "checkpoint quantifié pour vLLM (compressed-tensors, ex. FP8) : le module "
        f"'{model_type}' ne le décode pas — charger une conversion MLX (mlx_lm.convert depuis le bf16)"
    )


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
