"""Drafter speculatif (MTP) : un modele dont le dossier contient `drafter/config.json` se charge avec le
runner mlx-vlm, lance par l'interpreteur `decision_pythons["mlxvlm"]`.

Faux runners seulement (`fake_runner.py`, mode dans `mode.txt` du modele) : aucun modele n'est charge.
"""

import hashlib
import http.client
import json
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one import models, sync_master
from one.app import Engine
from one.config import Config
from one.supervisor import VLM_RUNNER, Runner, drafter_runner_command

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
BIG_RAM = 10**12
CONFIG_TEXT = json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})
AUTO_MAP = json.dumps({"model_type": "qwen3", "auto_map": {"AutoModel": "modeling.Modele"}})
DRAFTER_TEXT = json.dumps({"model_type": "qwen3_mtp"})
CONFIG_NAMES = ("config.json", "tokenizer_config.json", "processor_config.json", "preprocessor_config.json")


def model(folder: Path, mode: str = "gen", config: str = CONFIG_TEXT) -> Path:
    """Dossier de modele factice : config, poids, mode.txt."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(config, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * 100)
    (folder / "mode.txt").write_text(mode, encoding="utf-8")
    return folder


def with_drafter(folder: Path, mode: str = "gen", config: str = DRAFTER_TEXT) -> Path:
    """Ajoute un drafter (`drafter/config.json` + poids) au modele `folder`."""
    draft = folder / "drafter"
    draft.mkdir(parents=True, exist_ok=True)
    (draft / "config.json").write_text(config, encoding="utf-8")
    (draft / "model.safetensors").write_bytes(b"d" * 40)
    return folder


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    """Requete HTTP reelle, corps JSON rendu."""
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


def state(base: str) -> dict:
    return js(base, "GET", "/admin/state")[1]


def tree_size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runner_for(path: str) -> Runner:
    """Faux runner dont le mode est lu dans `mode.txt` du modele."""
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE), mode], {"MLX_WORLD_SIZE": "1"})


@pytest.fixture
def build(serve):
    """Fabrique de serveurs sur un Engine qui enregistre les appels des deux fabriques de runner.

    `build(tmp_path, pythons)` rend (base, engine, root, calls). Les Engines sont arretes a la fin.
    """
    engines: list[Engine] = []

    def make(tmp_path: Path, pythons: dict[str, str]):
        calls = {"runner": [], "drafter": []}
        root = tmp_path / "models"

        def runner_factory(path: str) -> Runner:
            calls["runner"].append(path)
            return runner_for(path)

        def drafter_factory(python: str, path: str, draft: str) -> Runner:
            calls["drafter"].append((python, path, draft))
            return runner_for(path)

        engine = Engine(
            Config(models_dir=root),
            runner_factory=runner_factory,
            drafter_runner_factory=drafter_factory,
            load_timeout_s=TIMEOUT,
            ram_bytes=lambda: BIG_RAM,
            decision_pythons=pythons,
            decision_probe=lambda path: {"ok": False, "error": "pas un modele de decision"},
        )
        engines.append(engine)
        return serve(engine), engine, root, calls

    yield make
    for engine in engines:
        engine.shutdown()


@pytest.fixture
def local(build, tmp_path):
    return build(tmp_path, {"mlx": sys.executable, "mlxvlm": "/some/python"})


# --- commande du runner mlx-vlm ----------------------------------------------------------------


def test_drafter_runner_command_launches_the_vlm_runner_with_its_env(tmp_path):
    model_dir = model(tmp_path / "qwen")
    draft_dir = with_drafter(model_dir) / "drafter"
    command, env = drafter_runner_command("/some/python", model_dir, draft_dir)
    assert command == ["/some/python", str(VLM_RUNNER)]
    assert VLM_RUNNER.name == "runner_vlm.py" and VLM_RUNNER.parent.name == "vlm"
    assert env["RUNNER_MODEL"] == str(model_dir.resolve())
    assert env["RUNNER_DRAFT_MODEL"] == str(draft_dir.resolve())
    assert env["HF_HUB_OFFLINE"] == "1"
    assert "MLX_METAL_FAST_SYNCH" not in env  # fige la generation speculative (voir supervisor)


# --- chargement : choix de la fabrique ----------------------------------------------------------


def test_model_with_drafter_loads_with_the_vlm_runner_of_the_mlxvlm_python(local):
    base, engine, root, calls = local
    folder = with_drafter(model(root / "qwen"))
    status, _ = js(base, "POST", "/admin/load", {"model": "qwen"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert calls["runner"] == []
    assert calls["drafter"] == [("/some/python", str(folder.resolve()), str(folder.resolve() / "drafter"))]


def test_model_without_drafter_uses_the_plain_runner_factory(local):
    base, engine, root, calls = local
    model(root / "plain")
    status, _ = js(base, "POST", "/admin/load", {"model": "plain"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert len(calls["runner"]) == 1 and calls["drafter"] == []


def test_drafter_without_mlxvlm_python_is_422_and_changes_nothing(build, tmp_path):
    base, engine, root, calls = build(tmp_path, {"mlx": sys.executable})
    with_drafter(model(root / "qwen"))
    status, obj = js(base, "POST", "/admin/load", {"model": "qwen"})
    assert status == 422
    assert obj["error"]["type"] == "drafter_backend_not_installed"
    assert "ODYSSAI_ONE_PYTHON_MLXVLM" in obj["error"]["message"]
    assert calls == {"runner": [], "drafter": []}
    s = state(base)
    assert (s["runner"], s["model"], s["error"]) == ("absent", None, None)
    assert not engine.loading


def test_runner_that_dies_before_ready_shows_its_stderr_in_state(local):
    base, engine, root, calls = local
    with_drafter(model(root / "casse", mode="die"))
    status, _ = js(base, "POST", "/admin/load", {"model": "casse"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    s = state(base)
    assert s["runner"] == "error"
    assert "le runner est mort avant ready" in s["error"]
    assert "faux runner erreur 29" in s["error"]


# --- /admin/state : drapeau annonce par le runner ------------------------------------------------


def test_state_shows_the_drafter_announced_in_ready(local):
    base, engine, root, calls = local
    with_drafter(model(root / "qwen", mode="drafter"))
    js(base, "POST", "/admin/load", {"model": "qwen"})
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["drafter"] == {"kind": "mtp"}


def test_state_drafter_is_none_when_ready_does_not_announce_one(local):
    base, engine, root, calls = local
    model(root / "plain", mode="ready")
    js(base, "POST", "/admin/load", {"model": "plain"})
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["runner"] == "ready"
    assert state(base)["drafter"] is None


def test_state_drafter_is_none_without_runner(local):
    base, _, _, _ = local
    assert state(base)["drafter"] is None


# --- scan, taille, entree locale ----------------------------------------------------------------


def test_scan_does_not_list_the_drafter_folder_at_top_level(tmp_path):
    with_drafter(model(tmp_path / "qwen"))
    assert [item["id"] for item in models.scan(tmp_path)] == ["qwen"]


def test_scan_does_not_list_the_drafter_folder_under_a_publisher(tmp_path):
    with_drafter(model(tmp_path / "pub" / "qwen"))
    assert [item["id"] for item in models.scan(tmp_path)] == ["pub/qwen"]


def test_size_bytes_includes_the_drafter_files(tmp_path):
    folder = with_drafter(model(tmp_path / "qwen"))
    entry = models.scan(tmp_path)[0]
    assert entry["size_bytes"] == tree_size(folder)
    assert entry["size_bytes"] > 100 + len(CONFIG_TEXT)


def test_entry_drafter_gives_its_model_type_and_none_without_drafter(tmp_path):
    with_drafter(model(tmp_path / "avec"))
    model(tmp_path / "sans")
    items = {item["id"]: item for item in models.scan(tmp_path)}
    assert items["avec"]["drafter"] == {"model_type": "qwen3_mtp"}
    assert items["sans"]["drafter"] is None


def test_entry_drafter_model_type_is_none_when_drafter_config_is_unreadable(tmp_path):
    with_drafter(model(tmp_path / "casse"), config="{pas du json")
    assert models.scan(tmp_path)[0]["drafter"] == {"model_type": None}


# --- synchronisation : le manifeste couvre drafter/ -------------------------------------------------


def test_manifest_lists_drafter_config_at_its_relative_path(tmp_path):
    folder = with_drafter(model(tmp_path / "qwen"))
    doc = sync_master.manifest("qwen", folder)
    by_path = {item["path"]: item for item in doc["files"]}
    assert "drafter/config.json" in by_path
    assert by_path["drafter/config.json"]["sha256"] == file_sha(folder / "drafter" / "config.json")


# --- confiance : code dans drafter/ -----------------------------------------------------------------


def test_py_in_drafter_makes_custom_code_and_is_listed_with_its_path(tmp_path):
    folder = model(tmp_path / "qwen")
    with_drafter(folder)
    (folder / "drafter" / "modeling.py").write_text("MODELE = 1\n", encoding="utf-8")
    assert models.has_custom_code(folder) is True
    assert models.code_files(folder) == ["drafter/modeling.py"]


def test_auto_map_in_drafter_config_makes_custom_code_and_changes_the_digest(tmp_path):
    folder = model(tmp_path / "qwen")
    with_drafter(folder, config=AUTO_MAP)
    assert models.has_custom_code(folder) is True
    before = models.code_digest(folder)
    (folder / "drafter" / "config.json").write_text(AUTO_MAP.replace("Modele", "Autre"), encoding="utf-8")
    assert models.code_digest(folder) != before


def test_digest_without_drafter_keeps_the_old_formula(tmp_path):
    folder = model(tmp_path / "qwen", config=AUTO_MAP)
    (folder / "modeling.py").write_text("MODELE = 1\n", encoding="utf-8")
    rows = [(rel, file_sha(folder / rel)) for rel in models.code_files(folder)]
    rows += [(name, file_sha(folder / name)) for name in CONFIG_NAMES if (folder / name).is_file()]
    text = "".join(f"{rel}\t{digest}\n" for rel, digest in sorted(rows))
    assert models.code_digest(folder) == hashlib.sha256(text.encode("utf-8")).hexdigest()


# --- modeles vision : runner mlx-vlm sans brouillon ----------------------------------------------

VISION_TEXT = json.dumps({"model_type": "qwen3_vl", "vision_config": {"depth": 2}})
MTP_TEXT = json.dumps({"model_type": "qwen3", "mtp_config": {"layers": 1}})


def test_drafter_runner_command_without_draft_leaves_the_env_var_out(tmp_path):
    model_dir = model(tmp_path / "vl", config=VISION_TEXT)
    command, env = drafter_runner_command("/some/python", model_dir)
    assert command == ["/some/python", str(VLM_RUNNER)]
    assert env["RUNNER_MODEL"] == str(model_dir.resolve())
    assert "RUNNER_DRAFT_MODEL" not in env


def test_vision_model_without_drafter_loads_on_the_vlm_runner_with_no_draft(local):
    base, engine, root, calls = local
    folder = model(root / "vl", config=VISION_TEXT)
    status, _ = js(base, "POST", "/admin/load", {"model": "vl"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert calls["runner"] == []
    assert calls["drafter"] == [("/some/python", str(folder.resolve()), None)]
    assert engine.vision is True
    assert engine.models()[0]["vision"] is True
    s = state(base)
    assert s["vision"] is True and s["model"] == "vl"


def test_vision_flag_is_cleared_by_unload(local):
    base, engine, root, calls = local
    model(root / "vl", config=VISION_TEXT)
    js(base, "POST", "/admin/load", {"model": "vl"})
    assert engine.wait_loaded(TIMEOUT)
    status, _ = js(base, "POST", "/admin/unload")
    assert status == 200
    assert engine.vision is False
    assert state(base)["vision"] is False


def test_text_model_is_not_vision_and_its_models_entry_says_so(local):
    base, engine, root, calls = local
    model(root / "plain")
    js(base, "POST", "/admin/load", {"model": "plain"})
    assert engine.wait_loaded(TIMEOUT)
    assert engine.vision is False
    assert engine.models()[0]["vision"] is False


def test_vision_model_without_mlxvlm_python_is_422_for_the_vision_reason(build, tmp_path):
    base, engine, root, calls = build(tmp_path, {"mlx": sys.executable})
    model(root / "vl", config=VISION_TEXT)
    status, obj = js(base, "POST", "/admin/load", {"model": "vl"})
    assert status == 422
    assert obj["error"]["type"] == "drafter_backend_not_installed"
    assert "lit les images" in obj["error"]["message"]
    assert calls == {"runner": [], "drafter": []}
    assert engine.vision is False


def test_vision_model_in_batch_goes_to_the_mlxlm_runner_and_is_not_vision(tmp_path):
    batched: list[str] = []

    def batch_factory(path: str) -> Runner:
        batched.append(path)
        return runner_for(path)

    engine = Engine(
        Config(models_dir=tmp_path / "models"),
        runner_factory=lambda path: runner_for(path),
        drafter_runner_factory=lambda python, path, draft: pytest.fail("pas de runner mlx-vlm en lot"),
        batch_runner_factory=batch_factory,
        load_timeout_s=TIMEOUT,
        ram_bytes=lambda: BIG_RAM,
        decision_pythons={"mlx": sys.executable, "mlxvlm": "/some/python"},
        decision_probe=lambda path: {"ok": False, "error": "pas un modele de decision"},
    )
    try:
        model(tmp_path / "models" / "vl", config=VISION_TEXT)
        engine.load("vl", batch=True)
        assert engine.wait_loaded(TIMEOUT)
        assert len(batched) == 1
        assert engine.vision is False
    finally:
        engine.shutdown()


def test_mtp_model_is_its_own_drafter_on_the_vlm_runner(local):
    base, engine, root, calls = local
    folder = model(root / "mtp", config=MTP_TEXT)
    (folder / "mtp.safetensors").write_bytes(b"m" * 20)
    js(base, "POST", "/admin/load", {"model": "mtp"})
    assert engine.wait_loaded(TIMEOUT)
    assert calls["drafter"] == [("/some/python", str(folder.resolve()), str(folder.resolve()))]
    assert engine.vision is False
