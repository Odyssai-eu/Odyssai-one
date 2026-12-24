"""Persisted configuration for Odyssai-one."""

from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

MODES = ("normal", "replica", "decision")
ROLES = ("master", "replica")
# Cluster secret: 32 bytes in hexadecimal.
SECRET_RE = re.compile(r"[0-9a-fA-F]{64}")


def default_home() -> Path:
    """Root folder: overridable via ODYSSAI_ONE_HOME."""
    override = os.environ.get("ODYSSAI_ONE_HOME")
    if override:
        return Path(override).expanduser()
    return Path.home() / "Library" / "Application Support" / "Odyssai-one"


def default_path() -> Path:
    return default_home() / "config.json"


def default_models_dir() -> Path:
    """Models folder: `<ODYSSAI_ONE_HOME>/models` if the variable is set,
    otherwise `~/odyssai-one/models`."""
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
    # Continuous batching: the conversation runner serves several requests at once (see supervisor).
    batch: bool = False
    api_key: str | None = None
    models_dir: Path = field(default_factory=default_models_dir)
    role: str = "replica"
    cluster_secret: str | None = None


def _validate(cfg: Config) -> None:
    if cfg.mode not in MODES:
        raise ValueError(f"invalid mode: {cfg.mode!r} (expected: {', '.join(MODES)})")
    if cfg.role not in ROLES:
        raise ValueError(f"invalid role: {cfg.role!r} (expected: {', '.join(ROLES)})")
    if not isinstance(cfg.batch, bool):
        raise ValueError(f"invalid batch: {cfg.batch!r} (expected: boolean)")
    if isinstance(cfg.port, bool) or not isinstance(cfg.port, int):
        raise ValueError(f"invalid port: {cfg.port!r} (expected: integer)")
    if not 1 <= cfg.port <= 65535:
        raise ValueError(f"invalid port: {cfg.port!r} (expected: 1..65535)")
    if cfg.cluster_secret is not None and not (
        isinstance(cfg.cluster_secret, str) and SECRET_RE.fullmatch(cfg.cluster_secret)
    ):
        raise ValueError("invalid cluster_secret: 64 hexadecimal characters, or null")


def load(path: Path | str | None = None) -> Config:
    path = Path(path) if path is not None else default_path()
    if not path.exists():
        return Config()
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"invalid config: {path} must contain a JSON object")
    # Unknown keys dropped before construction: a key removed from a previous version is ignored
    # without error.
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
    os.chmod(tmp, 0o600)  # the file holds the API key and the cluster secret
    os.replace(tmp, path)
