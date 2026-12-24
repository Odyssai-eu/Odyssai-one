import json
from pathlib import Path

import pytest
from one.config import Config, default_models_dir, default_path, load, save


def test_defaults_without_file(tmp_path):
    cfg = load(tmp_path / "absent.json")
    assert cfg.mode == "normal"
    assert cfg.model is None
    assert cfg.port == 8686
    assert cfg.host == "127.0.0.1"
    assert cfg.autoload is True
    assert cfg.api_key is None
    assert cfg.role == "replica"
    assert cfg.cluster_secret is None


def test_save_load_roundtrip(tmp_path):
    path = tmp_path / "config.json"
    cfg = Config(
        mode="decision",
        model="qwen3",
        port=9000,
        host="0.0.0.0",
        autoload=True,
        api_key="secret",
        models_dir=tmp_path / "models",
        role="master",
        cluster_secret="ab" * 32,
    )
    save(cfg, path)
    loaded = load(path)
    assert loaded == cfg
    assert isinstance(loaded.models_dir, Path)
    # Indented JSON
    assert "\n" in path.read_text(encoding="utf-8")
    assert json.loads(path.read_text(encoding="utf-8"))["port"] == 9000


def test_unknown_key_ignored(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"mode": "replica", "inconnu": 42}), encoding="utf-8")
    cfg = load(path)
    assert cfg.mode == "replica"
    assert not hasattr(cfg, "inconnu")


def test_invalid_mode_rejected(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"mode": "bogus"}), encoding="utf-8")
    with pytest.raises(ValueError, match="mode"):
        load(path)


def test_odyssai_one_home_env_var(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSAI_ONE_HOME", str(tmp_path))
    assert default_path() == tmp_path / "config.json"
    cfg = load()
    assert isinstance(cfg, Config)


def test_autoload_is_on_by_default(tmp_path):
    assert Config().autoload is True
    assert load(tmp_path / "absent.json").autoload is True


def test_a_config_with_the_retired_catalog_url_still_loads(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps({"mode": "replica", "catalog_url": "https://example.org/models.json", "port": 9001}),
        encoding="utf-8",
    )
    cfg = load(path)
    assert (cfg.mode, cfg.port) == ("replica", 9001)
    assert not hasattr(cfg, "catalog_url")


def test_models_dir_defaults_to_the_user_folder_without_env_var(tmp_path, monkeypatch):
    monkeypatch.delenv("ODYSSAI_ONE_HOME", raising=False)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    assert default_models_dir() == tmp_path / "odyssai-one" / "models"
    assert Config().models_dir == tmp_path / "odyssai-one" / "models"


def test_models_dir_follows_odyssai_one_home_when_set(tmp_path, monkeypatch):
    monkeypatch.setenv("ODYSSAI_ONE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "ailleurs")
    assert default_models_dir() == tmp_path / "home" / "models"
    assert Config().models_dir == tmp_path / "home" / "models"


def test_saved_config_is_readable_by_its_owner_only(tmp_path):
    path = tmp_path / "config.json"
    save(Config(api_key="k" * 20), path)
    assert path.stat().st_mode & 0o777 == 0o600
