"""Detection du lanceur externe Splash, des familles prises en charge et de leurs brouillons DFlash2.

Bibliotheque standard seule. Aucune requete reseau : tout se resout localement sur le disque.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from one import config as one_config

# Chemin explicite vers le lanceur `splash`, ou `off`/`0`/`false` pour desactiver Splash.
SPLASH_ENV = "ODYSSAI_ONE_SPLASH"
# Dossier optionnel contenant les brouillons DFlash2 telecharges (ex. `~/splash/drafts`).
SPLASH_DRAFTS_ENV = "ODYSSAI_ONE_SPLASH_DRAFTS_DIR"
# Dossier du cache SSD persistant de Splash et plafond par modele.
SPLASH_CACHE_ENV = "ODYSSAI_ONE_SPLASH_CACHE_DIR"
SPLASH_CACHE_SIZE_ENV = "ODYSSAI_ONE_SPLASH_CACHE_SIZE"
DEFAULT_CACHE_SIZE = "16G"
# Concurrence par defaut de Splash (`--max-concurrent-requests`).
SPLASH_SLOTS = 4

DISABLED_VALUES = frozenset({"0", "off", "false", "no", "none"})
DEFAULT_LAUNCHER_PATHS = (
    Path.home() / ".local" / "bin" / "splash",
    Path("/opt/homebrew/bin/splash"),
    Path("/usr/local/bin/splash"),
)

# Familles Splash -> depots Hugging Face de brouillons DFlash2 (du plus recent au plus ancien).
FAMILY_DRAFTS: dict[str, tuple[str, ...]] = {
    "Qwen3.8-27B": ("incoai/Qwen3.8-27B-DFlash2", "z-lab/Qwen3.8-27B-DFlash2"),
    "Qwen3.6-35B-A3B": ("incoai/Qwen3.6-35B-A3B-DFlash2",),
    "Qwen3.5-122B-A10B": ("incoai/Ornith-1.5-122B-DFlash2",),
    "Qwen3.8-Flash-Next": ("incoai/Qwen3.8-Flash-Next-DFlash2",),
    "Qwen4-35B-A3B": ("incoai/Qwen4-35B-A3B-DFlash2", "RadixArk/Qwen4-35B-A3B-Dflash2"),
    "Flint": ("incoai/Flint-DFlash2",),
    "Inkling-2-Mini": ("incoai/Inkling-2-Mini-DFlash2",),
}

_ROOT_RE = re.compile(r'ROOT=["\']([^"\']+)["\']')


@dataclass(frozen=True)
class SplashTarget:
    """Resolution complete pour charger un modele local via Splash."""

    launcher: Path
    family: str
    draft_dir: Path


def _env_map(env: Mapping[str, str] | None) -> Mapping[str, str]:
    return os.environ if env is None else env


def find_launcher(env: Mapping[str, str] | None = None) -> Path | None:
    """Chemin executable du lanceur `splash`, ou None s'il est absent ou desactive."""
    environ = _env_map(env)
    raw = environ.get(SPLASH_ENV)
    if raw is not None:
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in DISABLED_VALUES:
            return None
        candidate = Path(cleaned).expanduser()
        return candidate if candidate.is_file() and os.access(candidate, os.X_OK) else None

    found = shutil.which("splash", path=environ.get("PATH"))
    if found:
        return Path(found)
    for candidate in DEFAULT_LAUNCHER_PATHS:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def find_engine_binary(launcher: Path) -> Path | None:
    """Binaire natif `engine/splash` associe au lanceur, pour `model-check` rapide. None si inconnu."""
    resolved = launcher.expanduser().resolve()
    direct = resolved.parent / "engine" / "splash"
    if direct.is_file() and os.access(direct, os.X_OK):
        return direct
    sibling = resolved.parent.parent / "engine" / "splash"
    if sibling.is_file() and os.access(sibling, os.X_OK):
        return sibling
    try:
        text = resolved.read_text(encoding="utf-8", errors="ignore")[:2048]
    except OSError:
        return None
    match = _ROOT_RE.search(text)
    if match:
        root_str = match.group(1).replace("$HOME", str(Path.home())).replace("${HOME}", str(Path.home()))
        candidate = Path(root_str) / "engine" / "splash"
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


def _read_json(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _is_dflash_draft(folder: Path) -> bool:
    """Vrai si `folder/config.json` decrit un brouillon DFlash/DFlash2 (et non une tete MTP)."""
    cfg = _read_json(folder / "config.json")
    if not cfg:
        return False
    model_type = str(cfg.get("model_type") or "").lower()
    spec_type = str(cfg.get("speculators_model_type") or "").lower()
    if "dflash" in model_type or "dflash" in spec_type:
        return True
    archs = cfg.get("architectures") or ()
    if isinstance(archs, list) and any("dflash" in str(a).lower() for a in archs):
        return True
    return "dflash_config" in cfg or "target_layer_ids" in cfg


def _detect_family_from_config(model_dir: Path) -> str | None:
    """Repli pur Python depuis `config.json` quand `engine/splash model-check` n'est pas disponible."""
    cfg = _read_json(model_dir / "config.json")
    if not cfg:
        return None
    model_type = str(cfg.get("model_type") or "")
    text_cfg = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else cfg
    if model_type == "inkling2_loop" or text_cfg.get("model_type") == "inkling2_loop_text":
        return "Inkling-2-Mini"
    if model_type == "qwen4_moe":
        return "Qwen4-35B-A3B"
    if model_type == "flint":
        return "Flint"
    return None


def detect_family(model_dir: Path, launcher: Path | None = None) -> str | None:
    """Nom de la famille Splash du dossier `model_dir`, ou None si le modele n'est pas pris en charge."""
    cfg_path = Path(model_dir) / "config.json"
    if not cfg_path.is_file():
        return None
    engine_bin = find_engine_binary(launcher) if launcher is not None else None
    if engine_bin is not None:
        try:
            proc = subprocess.run(
                [str(engine_bin), "model-check", "mlx-affine", "none", str(cfg_path)],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return _detect_family_from_config(Path(model_dir))
        if proc.returncode != 0:
            return None
        try:
            payload = json.loads(proc.stdout)
        except ValueError:
            return None
        family = payload.get("family")
        return family if isinstance(family, str) and family else None
    return _detect_family_from_config(Path(model_dir))


def _hf_snapshot(repo_id: str, hf_cache: Path) -> Path | None:
    """Snapshot local Hugging Face le plus recent pour `owner/name`, ou None."""
    hub_dir = hf_cache / f"models--{repo_id.replace('/', '--')}"
    snapshots = hub_dir / "snapshots"
    if not snapshots.is_dir():
        return None
    ref_main = hub_dir / "refs" / "main"
    if ref_main.is_file():
        rev = ref_main.read_text(encoding="utf-8", errors="ignore").strip()
        cand = snapshots / rev
        if (cand / "config.json").is_file():
            return cand
    for cand in sorted(snapshots.iterdir(), reverse=True):
        if cand.is_dir() and (cand / "config.json").is_file():
            return cand
    return None


def find_draft(
    model_dir: Path,
    family: str,
    models_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path | None:
    """Localise un brouillon DFlash2 sur le disque pour `family`, sans contact reseau."""
    environ = _env_map(env)
    embedded = Path(model_dir) / "drafter"
    if _is_dflash_draft(embedded):
        return embedded.resolve()

    repos = FAMILY_DRAFTS.get(family, ())
    draft_roots: list[Path] = []
    custom_root = environ.get(SPLASH_DRAFTS_ENV)
    if custom_root:
        draft_roots.append(Path(custom_root).expanduser())
    draft_roots.append(Path.home() / "splash" / "drafts")

    for repo in repos:
        owner, _, short = repo.partition("/")
        for root in draft_roots:
            for cand in (root / short, root / owner / short):
                if (cand / "config.json").is_file():
                    return cand.resolve()
        if models_dir is not None:
            cand = Path(models_dir) / owner / short
            if (cand / "config.json").is_file():
                return cand.resolve()

    hf_home = Path(environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))).expanduser()
    hf_hub = Path(environ.get("HF_HUB_CACHE", str(hf_home / "hub"))).expanduser()
    for repo in repos:
        snap = _hf_snapshot(repo, hf_hub)
        if snap is not None:
            return snap.resolve()
    return None


def default_cache_dir(env: Mapping[str, str] | None = None) -> Path:
    """Dossier du cache SSD persistant de Splash."""
    environ = _env_map(env)
    override = environ.get(SPLASH_CACHE_ENV)
    if override:
        return Path(override).expanduser()
    home = environ.get("ODYSSAI_ONE_HOME")
    base = Path(home).expanduser() if home else one_config.default_home()
    return base / "splash-cache"


def default_cache_size(env: Mapping[str, str] | None = None) -> str:
    """Taille maximale par modele du cache SSD Splash (ex. `16G`, `0` pour desactiver)."""
    environ = _env_map(env)
    val = (environ.get(SPLASH_CACHE_SIZE_ENV) or "").strip()
    return val or DEFAULT_CACHE_SIZE


def resolve_target(
    model_dir: Path,
    models_dir: Path | None = None,
    launcher: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> SplashTarget | None:
    """Rend un `SplashTarget` si Splash sait servir `model_dir` hors-ligne, sinon None."""
    exe = launcher if launcher is not None else find_launcher(env)
    if exe is None:
        return None
    family = detect_family(Path(model_dir), exe)
    if family is None:
        return None
    draft = find_draft(Path(model_dir), family, models_dir=models_dir, env=env)
    if draft is None:
        return None
    return SplashTarget(launcher=exe, family=family, draft_dir=draft)
