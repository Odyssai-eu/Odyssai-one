"""Dossier des modeles change depuis les reglages : `POST /admin/config {"models_dir": ...}`.

Effet immediat, sans redemarrage ; validation complete avant tout changement ; config.json relu ensuite.
Le moteur tourne sans modele charge : seuls les dossiers et la configuration sont en jeu.
"""

import http.client
import json
import os
import threading
from pathlib import Path
from urllib.parse import urlsplit

import one.config as cfgmod
import pytest
from one.app import Engine
from one.config import Config
from one.download import Downloads

TIMEOUT = 5
SAFE = b"poids" * 200


def call(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read().decode("utf-8"))
    finally:
        conn.close()


def pose_model(folder: Path) -> None:
    """Modele local minimal : une configuration et des poids, comme `models.scan` l'attend."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(SAFE)


@pytest.fixture
def home(tmp_path) -> Path:
    return tmp_path / "home"


@pytest.fixture
def served(serve, tmp_path, home):
    """Moteur dont le dossier des modeles est `tmp_path/models`. Rend (base, engine, config_path)."""
    config_path = home / "config.json"
    engine = Engine(
        Config(models_dir=tmp_path / "models", autoload=False),
        config_path=config_path,
    )
    yield serve(engine), engine, config_path
    engine.downloads.shutdown(TIMEOUT)


def test_a_new_models_dir_is_created_and_used_at_once(served, tmp_path):
    base, engine, config_path = served
    new = tmp_path / "nouveau" / "modeles"

    status, obj = call(base, "POST", "/admin/config", {"models_dir": str(new)})

    assert (status, obj["models_dir"]) == (200, str(new))
    assert new.is_dir()
    assert call(base, "GET", "/admin/config")[1]["models_dir"] == str(new)
    assert engine.config.models_dir == new
    assert engine.downloads.models_dir == new
    assert cfgmod.load(config_path).models_dir == new
    assert call(base, "GET", "/admin/state")[1]["restart_required"] is False


def test_a_model_posed_in_the_new_folder_is_listed(served, tmp_path):
    base, _, _ = served
    new = tmp_path / "nouveau"
    assert call(base, "POST", "/admin/config", {"models_dir": str(new)})[0] == 200
    pose_model(new / "qwen-local")

    status, obj = call(base, "GET", "/admin/models/local")

    assert status == 200
    assert [item["id"] for item in obj["models"]] == ["qwen-local"]


def test_a_tilde_path_is_expanded(served, tmp_path, monkeypatch):
    base, _, _ = served
    monkeypatch.setenv("HOME", str(tmp_path))

    status, obj = call(base, "POST", "/admin/config", {"models_dir": "~/Modeles"})

    assert (status, obj["models_dir"]) == (200, str(tmp_path / "Modeles"))
    assert (tmp_path / "Modeles").is_dir()


@pytest.mark.parametrize(
    "value, message",
    [
        ("modeles/relatif", "chemin absolu"),
        (3, "chaîne de caractères"),
        (None, "chaîne de caractères"),
        ("", "chaîne de caractères"),
    ],
    ids=["relatif", "non-chaine", "null", "vide"],
)
def test_an_invalid_models_dir_is_400_and_changes_nothing(served, tmp_path, value, message):
    base, engine, config_path = served
    before = engine.config.models_dir

    status, obj = call(base, "POST", "/admin/config", {"models_dir": value})

    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert message in obj["error"]["message"]
    assert engine.config.models_dir == before
    assert engine.downloads.models_dir == before
    assert not config_path.exists()


def test_a_file_in_place_of_the_folder_is_400(served, tmp_path):
    base, engine, config_path = served
    fichier = tmp_path / "pas-un-dossier"
    fichier.write_text("x", encoding="utf-8")

    status, obj = call(base, "POST", "/admin/config", {"models_dir": str(fichier)})

    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert "n'est pas un dossier" in obj["error"]["message"]
    assert fichier.read_text(encoding="utf-8") == "x"
    assert not config_path.exists()


@pytest.mark.skipif(hasattr(os, "geteuid") and os.geteuid() == 0, reason="root ecrit partout")
def test_a_read_only_folder_is_400_and_changes_nothing(served, tmp_path):
    base, engine, _ = served
    locked = tmp_path / "verrouille"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        status, obj = call(base, "POST", "/admin/config", {"models_dir": str(locked / "modeles")})
    finally:
        locked.chmod(0o700)
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert engine.config.models_dir != locked / "modeles"


def test_a_refused_request_does_not_create_the_new_folder(served, tmp_path):
    """Ordre des controles : la cle d'API requise pour publier est verifiee avant de creer le dossier."""
    base, engine, _ = served
    new = tmp_path / "jamais-cree"

    status, obj = call(base, "POST", "/admin/config", {"models_dir": str(new), "publish": True})

    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert "clé d'API" in obj["error"]["message"]
    assert not new.exists()
    assert engine.config.host == "127.0.0.1"


def test_models_dir_cannot_change_while_a_download_runs(served, tmp_path):
    """Un transfert reserve le moteur : son hachage est bloque ici, sans aucune requete reseau."""
    base, engine, _ = served
    gate = threading.Event()

    def hasher(path: Path) -> str:
        gate.wait(TIMEOUT)
        return "0" * 64

    models_dir = engine.config.models_dir
    engine.downloads = Downloads(models_dir, hasher=hasher)
    partial = models_dir / "acme" / "Gros.partial"
    partial.mkdir(parents=True)
    (partial / "model.safetensors").write_bytes(b"abcd")
    entry = {
        "id": "acme/Gros",
        # http hors machine locale : le telechargement, s'il allait au bout, serait refuse sans requete.
        "source": {"type": "url", "base_url": "http://exemple.invalid/m"},
        "files": [{"path": "model.safetensors", "size": 4, "sha256": "0" * 64}],
    }
    engine.downloads.start(entry)
    try:
        status, obj = call(base, "POST", "/admin/config", {"models_dir": str(tmp_path / "ailleurs")})
    finally:
        gate.set()
    assert engine.downloads.wait(TIMEOUT)
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert "transfert" in obj["error"]["message"]
    assert engine.downloads.models_dir == models_dir
    assert not (tmp_path / "ailleurs").exists()


def test_startup_creates_the_models_dir(tmp_path):
    folder = tmp_path / "pas" / "encore" / "la"
    engine = Engine(Config(models_dir=folder, autoload=False), config_path=tmp_path / "config.json")
    engine.startup()
    assert folder.is_dir()


def test_startup_survives_a_models_dir_that_cannot_be_created(tmp_path):
    (tmp_path / "fichier").write_text("x")
    config = Config(models_dir=tmp_path / "fichier" / "models", autoload=False)
    engine = Engine(config, config_path=tmp_path / "c.json")
    engine.startup()
    assert engine.local_models() == []
