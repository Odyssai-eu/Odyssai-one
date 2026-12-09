"""Modeles locaux : scan du disque, taille, controle de RAM, et commandes HTTP qui s'y rattachent.

Arborescences factices dans `tmp_path`, faux runner comme dans `test_admin.py` (mode dans `mode.txt`).
Aucun test ne lit le dossier de modeles de la machine ni ne charge un vrai modele.
"""

import http.client
import json
import os
import sys
from pathlib import Path
from urllib.parse import urlsplit

import one.server as server
import pytest
from one import models
from one.app import Engine
from one.config import Config
from one.supervisor import Runner

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]
CONFIG_TEXT = json.dumps({"model_type": "qwen3", "quantization": {"group_size": 64, "bits": 4}})
BIG_RAM = 10**12


def model(
    folder: Path, weights: int = 100, config: str | None = CONFIG_TEXT, mode: str | None = None
) -> Path:
    """Dossier de modele factice. `config=None` : pas de config.json. `mode` : ecrit mode.txt."""
    folder.mkdir(parents=True, exist_ok=True)
    if config is not None:
        (folder / "config.json").write_text(config, encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * weights)
    if mode is not None:
        (folder / "mode.txt").write_text(mode, encoding="utf-8")
    return folder


def tree_size(folder: Path) -> int:
    return sum(p.stat().st_size for p in folder.rglob("*") if p.is_file())


def factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE), mode], {"MLX_WORLD_SIZE": "1"})


def call(base: str, method: str, path: str, payload=None) -> tuple[int, str, str]:
    """Requete HTTP reelle, corps lu en entier. Rend (statut, type, corps)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read().decode("utf-8")
    finally:
        conn.close()


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    status, _, raw = call(base, method, path, payload)
    return status, json.loads(raw)


def state(base: str) -> dict:
    return js(base, "GET", "/admin/state")[1]


@pytest.fixture
def ram():
    """RAM simulee, modifiable par un test. Grande par defaut : tout modele tient."""
    return {"bytes": BIG_RAM}


@pytest.fixture
def local(serve, tmp_path, ram):
    """Serveur dont le dossier de modeles est `tmp_path/models` et qui charge les faux runners."""
    root = tmp_path / "models"
    engine = Engine(
        Config(models_dir=root),
        runner_factory=factory,
        load_timeout_s=TIMEOUT,
        ram_bytes=lambda: ram["bytes"],
    )
    base = serve(engine)
    yield base, engine, root
    engine.shutdown()


# --- scan ------------------------------------------------------------------------------------


def test_scan_finds_one_and_two_level_models_sorted_by_id(tmp_path):
    model(tmp_path / "qwen3-4bit")
    model(tmp_path / "mlx-community" / "qwen3-8bit")
    model(tmp_path / "alpha")
    ids = [item["id"] for item in models.scan(tmp_path)]
    assert ids == ["alpha", "mlx-community/qwen3-8bit", "qwen3-4bit"]


def test_dir_without_safetensors_is_ignored(tmp_path):
    (tmp_path / "sans-poids").mkdir()
    (tmp_path / "sans-poids" / "config.json").write_text("{}", encoding="utf-8")
    assert models.scan(tmp_path) == []


def test_dir_without_config_is_ignored(tmp_path):
    model(tmp_path / "sans-config", config=None)
    assert models.scan(tmp_path) == []


def test_hidden_dirs_and_files_are_ignored(tmp_path):
    model(tmp_path / ".cache")
    model(tmp_path / "mlx-community" / ".brouillon")
    partial = tmp_path / "partiel"
    partial.mkdir()
    (partial / "config.json").write_text(CONFIG_TEXT, encoding="utf-8")
    (partial / ".partial.safetensors").write_bytes(b"x")
    assert models.scan(tmp_path) == []


def test_invalid_config_is_listed_with_none(tmp_path):
    model(tmp_path / "casse", config="{pas du json")
    model(tmp_path / "liste", config="[1, 2]")
    items = {item["id"]: item for item in models.scan(tmp_path)}
    assert set(items) == {"casse", "liste"}
    for item in items.values():
        assert (item["model_type"], item["quantization"]) == (None, None)


def test_quantization_object_is_kept_and_absent_is_none(tmp_path):
    model(tmp_path / "quant")
    model(tmp_path / "nue", config=json.dumps({"model_type": "llama"}))
    items = {item["id"]: item for item in models.scan(tmp_path)}
    assert items["quant"]["quantization"] == {"group_size": 64, "bits": 4}
    assert items["quant"]["model_type"] == "qwen3"
    assert items["nue"]["quantization"] is None
    assert items["nue"]["model_type"] == "llama"


def test_path_is_absolute_and_resolved(tmp_path):
    folder = model(tmp_path / "qwen3-4bit")
    (item,) = models.scan(str(tmp_path))
    assert os.path.isabs(item["path"])
    assert item["path"] == str(folder.resolve())


def test_missing_models_dir_gives_empty_list(tmp_path):
    assert models.scan(tmp_path / "absent") == []


def test_model_does_not_recurse_into_a_model(tmp_path):
    model(tmp_path / "outer")
    model(tmp_path / "outer" / "sub")
    assert [item["id"] for item in models.scan(tmp_path)] == ["outer"]


# --- taille ----------------------------------------------------------------------------------


def test_size_is_exact_sum_including_subfolders_and_links(tmp_path):
    folder = model(tmp_path / "qwen3-4bit", weights=100)
    (folder / "shards").mkdir()
    (folder / "shards" / "extra.bin").write_bytes(b"y" * 50)
    blob = tmp_path / "blobs"
    blob.mkdir()
    (blob / "lien.bin").write_bytes(b"z" * 30)
    os.symlink(blob, folder / "lie")
    (item,) = models.scan(tmp_path)
    assert item["size_bytes"] == len(CONFIG_TEXT) + 100 + 50 + 30
    assert models.folder_size(folder) == item["size_bytes"]


def test_folder_size_terminates_on_a_symlink_cycle(tmp_path):
    folder = model(tmp_path / "boucle", weights=100)
    os.symlink(folder, folder / "retour")
    assert models.folder_size(folder) == len(CONFIG_TEXT) + 100


# --- RAM -------------------------------------------------------------------------------------


def test_fits_boundary():
    assert models.fits(800, 1000) is True
    assert models.fits(801, 1000) is False


def test_ram_bytes_is_a_positive_int():
    ram = models.ram_bytes()
    assert isinstance(ram, int) and ram > 0


# --- resolve ---------------------------------------------------------------------------------


def test_resolve_by_id_path_and_unknown(tmp_path):
    folder = model(tmp_path / "mlx-community" / "qwen3-4bit")
    assert models.resolve(tmp_path, "mlx-community/qwen3-4bit") == folder.resolve()
    assert models.resolve(tmp_path, str(folder)) == folder
    assert models.resolve(tmp_path, "inconnu") is None
    assert models.resolve(tmp_path, "") is None


# --- HTTP ------------------------------------------------------------------------------------


def test_models_local_lists_the_disk(local):
    base, _, root = local
    model(root / "qwen3-4bit")
    model(root / "mlx-community" / "qwen3-8bit")
    status, obj = js(base, "GET", "/admin/models/local")
    assert status == 200
    assert [item["id"] for item in obj["models"]] == ["mlx-community/qwen3-8bit", "qwen3-4bit"]
    assert obj["models"][1]["quantization"] == {"group_size": 64, "bits": 4}


def test_load_by_id_becomes_ready(local):
    base, engine, root = local
    model(root / "mlx-community" / "qwen3-4bit", mode="gen")
    status, obj = js(base, "POST", "/admin/load", {"model": "mlx-community/qwen3-4bit"})
    assert (status, obj) == (202, {"status": "loading", "model": "mlx-community/qwen3-4bit"})
    assert engine.wait_loaded(TIMEOUT)
    s = state(base)
    assert (s["runner"], s["model"], s["error"]) == ("ready", "mlx-community/qwen3-4bit", None)


def test_load_by_path_still_works(local, tmp_path):
    base, engine, _ = local
    folder = model(tmp_path / "ailleurs" / "custom", mode="gen")
    status, obj = js(base, "POST", "/admin/load", {"model": str(folder)})
    assert (status, obj) == (202, {"status": "loading", "model": "custom"})
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["model"] == "custom"


def test_too_large_is_422_and_changes_nothing(local, ram):
    base, engine, root = local
    folder = model(root / "gros", weights=2000, mode="gen")
    ram["bytes"] = 1000
    status, obj = js(base, "POST", "/admin/load", {"model": "gros"})
    assert status == 422
    assert obj["error"]["type"] == "model_too_large"
    assert obj["error"]["size_bytes"] == tree_size(folder)
    assert obj["error"]["ram_bytes"] == 1000
    assert isinstance(obj["error"]["message"], str) and obj["error"]["message"]
    s = state(base)
    assert (s["runner"], s["model"]) == ("absent", None)
    assert not engine.loading
    assert js(base, "GET", "/admin/activity")[1]["events"] == []


def test_force_loads_a_too_large_model(local, ram):
    base, engine, root = local
    model(root / "gros", weights=2000, mode="gen")
    ram["bytes"] = 1000
    status, obj = js(base, "POST", "/admin/load", {"model": "gros", "force": True})
    assert (status, obj["status"]) == (202, "loading")
    assert engine.wait_loaded(TIMEOUT)
    s = state(base)
    assert (s["runner"], s["model"]) == ("ready", "gros")


def test_force_must_be_a_boolean(local):
    base, engine, root = local
    model(root / "qwen3-4bit", mode="gen")
    status, obj = js(base, "POST", "/admin/load", {"model": "qwen3-4bit", "force": "yes"})
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert not engine.loading
    assert state(base)["runner"] == "absent"


def test_models_local_is_refused_outside_loopback(local, monkeypatch):
    base, _, _ = local
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    status, obj = js(base, "GET", "/admin/models/local")
    assert (status, obj["error"]["type"]) == (403, "forbidden")


def test_model_path_is_set_by_load_and_cleared_by_unload(local):
    base, engine, root = local
    folder = model(root / "mlx-community" / "qwen3-4bit", mode="gen")
    assert engine.model_path is None
    status, _ = js(base, "POST", "/admin/load", {"model": "mlx-community/qwen3-4bit"})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert engine.model_path == str(folder.resolve())
    assert engine.think_model() == str(folder.resolve())
    status, _ = js(base, "POST", "/admin/unload")
    assert status == 200
    assert engine.model_path is None
    assert engine.think_model() is None


def test_scan_ignores_partial_download_folders(tmp_path):
    for name in ("acme/done", "acme/half.partial", "solo.partial"):
        folder = tmp_path / name
        folder.mkdir(parents=True)
        (folder / "config.json").write_text("{}")
        (folder / "model.safetensors").write_bytes(b"x")
    assert [item["id"] for item in models.scan(tmp_path)] == ["acme/done"]


# --- checkpoints compressed-tensors (format vLLM) : refus sur les familles stock ------------------

FP8 = {"quant_method": "compressed-tensors", "format": "float-quantized"}


def test_compressed_tensors_stock_family_is_refused(tmp_path):
    folder = model(
        tmp_path / "qwen3-fp8", config=json.dumps({"model_type": "qwen3", "quantization_config": FP8})
    )
    message = models.compressed_tensors_refusal(folder)
    assert message is not None
    assert "'qwen3'" in message and "mlx_lm.convert" in message


def test_plain_stock_family_without_quantization_config_is_accepted(tmp_path):
    folder = model(tmp_path / "qwen3-bf16", config=json.dumps({"model_type": "qwen3"}))
    assert models.compressed_tensors_refusal(folder) is None


def test_compressed_tensors_outside_the_list_is_accepted(tmp_path):
    folder = model(
        tmp_path / "other", config=json.dumps({"model_type": "k2_horizon", "quantization_config": FP8})
    )
    assert models.compressed_tensors_refusal(folder) is None


@pytest.mark.parametrize(
    "quant",
    ["compressed-tensors", ["compressed-tensors"], 3, None],
    ids=["texte", "liste", "entier", "absent"],
)
def test_malformed_quantization_config_does_not_crash(tmp_path, quant):
    config = (
        {"model_type": "qwen3"} if quant is None else {"model_type": "qwen3", "quantization_config": quant}
    )
    folder = model(tmp_path / "bad", config=json.dumps(config))
    assert models.compressed_tensors_refusal(folder) is None


def test_non_text_model_type_does_not_crash(tmp_path):
    folder = model(
        tmp_path / "bad-type", config=json.dumps({"model_type": ["qwen3"], "quantization_config": FP8})
    )
    assert models.compressed_tensors_refusal(folder) is None


def test_load_of_compressed_tensors_is_422_and_changes_nothing(local):
    base, engine, root = local
    model(
        root / "qwen3-fp8", config=json.dumps({"model_type": "qwen3", "quantization_config": FP8}), mode="gen"
    )
    status, obj = js(base, "POST", "/admin/load", {"model": "qwen3-fp8"})
    assert status == 422
    assert obj["error"]["type"] == "compressed_tensors_refused"
    assert "mlx_lm.convert" in obj["error"]["message"]
    s = state(base)
    assert (s["runner"], s["model"]) == ("absent", None)


def test_local_list_shows_compressed_tensors_model(local):
    base, _, root = local
    model(
        root / "qwen3-fp8", config=json.dumps({"model_type": "qwen3", "quantization_config": "pas un dict"})
    )
    status, obj = js(base, "GET", "/admin/models/local")
    assert status == 200
    assert [item["id"] for item in obj["models"]] == ["qwen3-fp8"]


# --- vision et brouillon MTP (modeles qui lisent les images, modeles qui sont leur propre brouillon) -----


def _poids(folder: Path, config: dict | str | None, weights=("model.safetensors",)) -> Path:
    """Dossier de modele minimal : `config.json` (objet, texte brut, ou absent) et poids."""
    folder.mkdir(parents=True, exist_ok=True)
    if config is not None:
        text = config if isinstance(config, str) else json.dumps(config)
        (folder / "config.json").write_text(text, encoding="utf-8")
    for name in weights:
        (folder / name).write_bytes(b"x" * 10)
    return folder


def test_is_vision_true_only_for_a_vision_config_object(tmp_path):
    assert models.is_vision(_poids(tmp_path / "vl", {"vision_config": {"depth": 2}})) is True
    assert models.is_vision(_poids(tmp_path / "vide", {"vision_config": {}})) is True
    assert models.is_vision(_poids(tmp_path / "faux", {"vision_config": "oui"})) is False
    assert models.is_vision(_poids(tmp_path / "rien", {"model_type": "qwen3"})) is False
    assert models.is_vision(tmp_path / "absent") is False


def test_is_vision_never_raises_on_an_unreadable_config(tmp_path):
    assert models.is_vision(_poids(tmp_path / "casse", "{pas du json")) is False
    assert models.is_vision(_poids(tmp_path / "liste", "[1, 2]")) is False


def test_scan_entry_carries_vision(tmp_path):
    _poids(tmp_path / "vl", {"model_type": "qwen3_vl", "vision_config": {"depth": 2}})
    _poids(tmp_path / "texte", {"model_type": "qwen3"})
    items = {item["id"]: item for item in models.scan(tmp_path)}
    assert items["vl"]["vision"] is True
    assert items["texte"]["vision"] is False


def test_drafter_dir_is_the_model_itself_with_mtp_weights_and_config(tmp_path):
    folder = _poids(
        tmp_path / "mtp", {"mtp_config": {"layers": 1}}, weights=("model.safetensors", "mtp.safetensors")
    )
    assert models.drafter_dir(folder) == folder


def test_drafter_dir_needs_both_mtp_weights_and_mtp_config(tmp_path):
    sans_poids = _poids(tmp_path / "sans_poids", {"mtp_config": {"layers": 1}})
    sans_config = _poids(tmp_path / "sans_config", {"model_type": "qwen3"}, weights=("mtp.safetensors",))
    mtp_texte = _poids(tmp_path / "mtp_texte", {"mtp_config": "oui"}, weights=("mtp.safetensors",))
    assert models.drafter_dir(sans_poids) is None
    assert models.drafter_dir(sans_config) is None
    assert models.drafter_dir(mtp_texte) is None


def test_drafter_subfolder_keeps_priority_over_mtp(tmp_path):
    folder = _poids(tmp_path / "les_deux", {"mtp_config": {"layers": 1}}, weights=("mtp.safetensors",))
    draft = _poids(folder / "drafter", {"model_type": "qwen3_mtp"}, weights=())
    assert models.drafter_dir(folder) == draft
    assert models.drafter_info(folder) == {"model_type": "qwen3_mtp"}


def test_mlx_lm_knows_reads_the_package_and_its_remapping(tmp_path):
    from one import models

    package = tmp_path / "mlx_lm"
    (package / "models").mkdir(parents=True)
    (package / "models" / "qwen3.py").write_text("")
    (package / "models" / "llama.py").write_text("")
    (package / "utils.py").write_text('MODEL_REMAPPING = {\n    "mistral": "llama",\n}\n')

    def model(name, model_type):
        folder = tmp_path / name
        folder.mkdir()
        (folder / "config.json").write_text(json.dumps({"model_type": model_type}))
        return folder

    assert models.mlx_lm_knows(model("a", "qwen3"), package)
    assert models.mlx_lm_knows(model("b", "mistral"), package)
    assert not models.mlx_lm_knows(model("c", "qwen4_moe"), package)
    # Sans model_type lisible, rien n'est presume.
    (tmp_path / "d").mkdir()
    assert models.mlx_lm_knows(tmp_path / "d", package)
