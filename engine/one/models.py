"""Models present on disk and size check before loading. Standard library only."""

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
    """Hashing interrupted by its cancellation event (see `sha256_file`)."""


# Folder of a download in progress or interrupted (see download.py): never a model.
PARTIAL_SUFFIX = ".partial"
# Origin written at the end of a download: fingerprints of all the model's files.
# Documentary only: this origin grants no trust to the code (see `code_digest`).
ORIGIN_NAME = ".odyssai-one-origin.json"
# Configurations at the root of a model. An `auto_map` there makes Python code load (trust_remote_code),
# and their content is part of the code fingerprint.
CODE_CONFIG_FILES = (
    "config.json",
    "tokenizer_config.json",
    "processor_config.json",
    "preprocessor_config.json",
)
# Folder of a speculative drafter (MTP, DFlash, ...): owned by the model. A `drafter/config.json`
# present = a drafter.
# Its code and configurations enter the fingerprint and the code test, like those of the root.
DRAFTER_DIR = "drafter"
# MTP head embedded in the model itself: with `mtp_config` in its config.json, the model is its
# own drafter (see `drafter_dir`).
MTP_WEIGHTS = "mtp.safetensors"
# Markers of an embeddings model (sentence-transformers): `modules.json` at the root, or the
# `1_Pooling/config.json` alone (conversions without `modules.json`). Either one is enough to recognize it.
MODULES_FILE = "modules.json"
POOLING_CONFIG = "1_Pooling/config.json"


# Stock families whose MLX runner does not decode a compressed-tensors checkpoint (FP8, ...):
# it reads the weights as raw bytes. Such a checkpoint is refused at load time
# (see `compressed_tensors_refusal`).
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
    """Sum of the sizes of all files under `path`, recursively, symlinks followed."""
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
                # Broken link or file gone during the walk: it weighs nothing.
                continue
    return total


def _is_model_dir(folder: Path) -> bool:
    # Splash recipe alone (`splash.json`, Hub model): a model that Splash serves without local weights.
    if (folder / "splash.json").is_file() and not (folder / "config.json").is_file():
        return True
    # Neutrino-2: `.weights` weights (no .safetensors), served by the fermion engine.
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
    """Folder of the mlx-lm package of this interpreter (the one used by the text runner), without importing
    it; None otherwise."""
    import importlib.util

    try:
        spec = importlib.util.find_spec("mlx_lm")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(next(iter(spec.submodule_search_locations)))


def _mlx_lm_table(package: Path, name: str) -> dict:
    """Renaming table `name` of mlx-lm (`MODEL_REMAPPING`, ...), read from `utils.py` without importing it."""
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
    """True if mlx-lm knows how to build this model: `models/<model_type>.py`, after its renaming table.

    `package`: folder of the mlx-lm package, by default the one of this interpreter. With no package found or
    no
    readable `model_type`, returns True: nothing is assumed, the runner will say itself what it refuses.
    """
    config = _read_config(Path(path))
    model_type = config.get("model_type")
    package = package if package is not None else _mlx_lm_package()
    if package is None or not isinstance(model_type, str) or not model_type:
        return True
    # Same order as `mlx_lm.utils._get_classes`: architecture first, then type renaming.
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
    """True if the folder's `config.json` has a `vision_config` key whose value is an object.
    Never raises: a missing or unreadable file gives False."""
    return isinstance(_read_config(Path(path)).get("vision_config"), dict)


def drafter_dir(path: Path) -> Path | None:
    """Folder of the drafter of model `path`, or None.

    `<path>/drafter` if this folder contains a `config.json` (a drafter). Otherwise, if the folder has
    `mtp.safetensors` AND an `mtp_config` (object) in its `config.json`, the model is its own
    draft: `path` itself. Otherwise None.
    """
    root = Path(path)
    folder = root / DRAFTER_DIR
    if (folder / "config.json").is_file():
        return folder
    if (root / MTP_WEIGHTS).is_file() and isinstance(_read_config(root).get("mtp_config"), dict):
        return root
    return None


def drafter_info(path: Path) -> dict | None:
    """None without a drafter, else `{"model_type": ...}` from the drafter's `config.json` (None: unreadable).

    For a model that is its own draft, it is the model's own `config.json`."""
    folder = drafter_dir(path)
    if folder is None:
        return None
    return {"model_type": _read_config(folder).get("model_type")}


def sha256_file(path: Path, cancel: threading.Event | None = None) -> str:
    """Hexadecimal sha256 fingerprint. `cancel` (optional) is read between two blocks; if set, raises
    `HashCancelled`."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            if cancel is not None and cancel.is_set():
                raise HashCancelled(str(path))
            digest.update(block)
    return digest.hexdigest()


def code_files(path: Path) -> list[str]:
    """Relative paths (with `/`) of all `*.py` files in the folder, sorted.

    Recursive. Hidden folders and files (names starting with `.`) are ignored. A symlink to a folder is
    followed,
    unless it leads back to a folder already on the current path: no loop.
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
    """Contents of `path` if it is a readable JSON object, otherwise None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _config_paths(root: Path) -> list[Path]:
    """Model code configurations: those at the root, then those in `drafter/`."""
    return [root / name for name in CODE_CONFIG_FILES] + [
        root / DRAFTER_DIR / name for name in CODE_CONFIG_FILES
    ]


def has_custom_code(path: Path) -> bool:
    """True if the model embeds Python code: a `*.py` (drafter included), or an `auto_map` in a
    code configuration, at the root or in `drafter/`."""
    root = Path(path)
    if code_files(root):
        return True
    return any(
        (data := _json_object(config)) is not None and "auto_map" in data for config in _config_paths(root)
    )


def code_digest(path: Path) -> str:
    """Fingerprint of a model's code: hex sha256 of the sorted list `<path>\\t<sha256>` per file.

    Files: all `*.py` (`code_files`) and the `CODE_CONFIG_FILES` present at the root, then the
    same configurations in `drafter/` (key `drafter/<name>`). Changing one of these files changes
    the fingerprint; weights, `mode.txt` and the rest are not included. Without `drafter/`, the list is the
    same as before.
    Raises OSError if a listed file becomes unreadable.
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
    """True if `path` is an embeddings model: `modules.json` (file) at the root, or
    `1_Pooling/config.json` (file). The only recognition rule."""
    root = Path(path)
    return (root / MODULES_FILE).is_file() or (root / POOLING_CONFIG).is_file()


def embeddings_refusal(path: Path | str) -> str | None:
    """Refusal message if a pooling module referenced by `modules.json` lacks its `config.json`, else None.

    Without `modules.json`, or if it is unreadable or malformed: None. Never raises.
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
                "incomplete embeddings model: `"
                f"{config.as_posix()}` is missing (it describes the pooling; vectors would be wrong)"
                " — use a conversion that includes it"
            )
    return None


def _json_list(path: Path) -> list | None:
    """Contents of `path` if it is a readable JSON list, otherwise None."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, list) else None


def _entry(folder: Path, model_id: str, trusted: Callable[[Path], bool] | None) -> dict:
    config = _read_config(folder)
    custom = has_custom_code(folder)
    # Without code, nothing to approve: trusted. With code, only the callback (the registry) decides.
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
    """Lists the models in `models_dir`, searched at two levels: `<folder>` and `<publisher>/<folder>`.

    `trusted(path)` says whether the code of a model with code is approved. Without a callback, any model with
    code is unapproved. A model without code is always trusted (nothing to approve).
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
    """Refusal message if the model in `folder` is a compressed-tensors checkpoint of a family in
    `NO_COMPRESSED_TENSORS`, otherwise None. Never raises: a malformed `quantization_config` or `model_type`
    refuses nothing (the local list displays them as they are).
    """
    config = _read_config(Path(folder))
    quant = config.get("quantization_config")
    if not isinstance(quant, dict) or quant.get("quant_method") != "compressed-tensors":
        return None
    model_type = config.get("model_type")
    if not isinstance(model_type, str) or model_type not in NO_COMPRESSED_TENSORS:
        return None
    return (
        "checkpoint quantized for vLLM (compressed-tensors, e.g. FP8): the module "
        f"'{model_type}' does not decode it — load an MLX conversion (mlx_lm.convert from bf16)"
    )


def resolve(models_dir: Path | str, ref: str) -> Path | None:
    """Path of the model designated by `ref`: its id in the local list, otherwise an existing folder."""
    if not ref:
        return None
    for item in scan(models_dir):
        if item["id"] == ref:
            return Path(item["path"])
    candidate = Path(ref)
    if candidate.is_dir():
        return candidate
    return None
