"""Configuration persistee d'Odyssai-one."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MODES = ("normal", "replica", "decision")
ROLES = ("master", "replica")
# Secret de grappe : 32 octets en hexadecimal.
SECRET_RE = re.compile(r"[0-9a-fA-F]{64}")


def default_home() -> Path:
    """Dossier racine : surchargeable par ODYSSAI_ONE_HOME."""
    override = os.environ.get("ODYSSAI_ONE_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / "Library" / "Application Support" / "Odyssai-one"


def default_path() -> Path:
    return default_home() / "config.json"


def default_models_dir() -> Path:
    """Dossier des modeles : `<ODYSSAI_ONE_HOME>/models` si la variable est posee,
    sinon `~/odyssai-one/models`."""
    if os.environ.get("ODYSSAI_ONE_HOME"):
        return default_home() / "models"
    return Path.home() / "odyssai-one" / "models"


@dataclass
class Config:
    mode: str = "normal"
    model: str | None = None
    embeddings_model: str | None = None
    port: int = 8686
    host: str = "127.0.0.1"
    autoload: bool = True
    # Lot continu : le runner de conversation sert plusieurs requetes a la fois (voir supervisor).
    batch: bool = False
    api_key: str | None = None
    models_dir: Path = field(default_factory=default_models_dir)
    role: str = "replica"
    cluster_secret: str | None = None


def _validate(cfg: Config) -> None:
    if cfg.mode not in MODES:
        raise ValueError(f"mode invalide : {cfg.mode!r} (attendu : {', '.join(MODES)})")
    if cfg.role not in ROLES:
        raise ValueError(f"role invalide : {cfg.role!r} (attendu : {', '.join(ROLES)})")
    if not isinstance(cfg.batch, bool):
        raise ValueError(f"batch invalide : {cfg.batch!r} (attendu : booleen)")
    if isinstance(cfg.port, bool) or not isinstance(cfg.port, int):
        raise ValueError(f"port invalide : {cfg.port!r} (attendu : entier)")
    if not 1 <= cfg.port <= 65535:
        raise ValueError(f"port invalide : {cfg.port!r} (attendu : 1..65535)")
    if cfg.cluster_secret is not None and not (
        isinstance(cfg.cluster_secret, str) and SECRET_RE.fullmatch(cfg.cluster_secret)
    ):
        raise ValueError("cluster_secret invalide : 64 caractères hexadécimaux, ou null")


def load(path: Path | str | None = None) -> Config:
    path = Path(path) if path is not None else default_path()
    if not path.exists():
        return Config()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"config invalide : {path} doit contenir un objet JSON")
    # Cles inconnues ecartees avant la construction : une cle retiree d'une version precedente est ignoree
    # sans erreur.
    known = {f.name for f in fields(Config)}
    kwargs = {k: v for k, v in data.items() if k in known}
    if "models_dir" in kwargs and kwargs["models_dir"] is not None:
        kwargs["models_dir"] = Path(kwargs["models_dir"]).expanduser()
    cfg = Config(**kwargs)
    _validate(cfg)
    return cfg


def save(config: Config, path: Path | str | None = None) -> None:
    path = Path(path) if path is not None else default_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = asdict(config)
    payload["models_dir"] = str(payload["models_dir"])
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.chmod(tmp, 0o600)  # le fichier porte la cle d'API et le secret de grappe
    os.replace(tmp, path)
