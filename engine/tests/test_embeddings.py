"""Modeles d'embeddings : reconnaissance, chargement a cote du chat, controle de taille, HTTP /v1/embeddings.

Faux processus seulement : `fake_runner.py` en mode `gen` pour le chat, en mode `embed` pour les embeddings.
Aucun modele n'est charge.
"""

import base64
import http.client
import json
import struct
import sys
from pathlib import Path
from unittest import mock
from urllib.parse import urlsplit

import pytest
from one import models
from one.app import EmbeddingsBackendMissing, Engine, TooLarge
from one.config import Config
from one.supervisor import Runner

FAKE = Path(__file__).resolve().parent / "fake_runner.py"
TIMEOUT = 5
BIG_RAM = 10**12
ENV = {"MLX_WORLD_SIZE": "1"}
MODULES = [
    {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
    {"idx": 1, "name": "1", "path": "1_Pooling", "type": "sentence_transformers.models.Pooling"},
]


def chat_model(folder: Path, weights: int = 100) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "qwen3"}), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"x" * weights)
    return folder


def embed_model(folder: Path, weights: int = 100, pooling: bool = True, modules: bool = True) -> Path:
    """Modele d'embeddings factice : config, poids, `modules.json` et `1_Pooling/config.json` (optionnels)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "bert"}), encoding="utf-8")
    (folder / "x.safetensors").write_bytes(b"e" * weights)
    if modules:
        (folder / "modules.json").write_text(json.dumps(MODULES), encoding="utf-8")
    if pooling:
        (folder / "1_Pooling").mkdir(exist_ok=True)
        (folder / "1_Pooling" / "config.json").write_text("{}", encoding="utf-8")
    return folder


def call(base: str, method: str, path: str, payload=None, headers=None) -> tuple[int, dict | None]:
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        head = {"Content-Type": "application/json"} if data is not None else {}
        head.update(headers or {})
        conn.request(method, path, body=data, headers=head)
        resp = conn.getresponse()
        raw = resp.read()
        return resp.status, (json.loads(raw.decode("utf-8")) if raw else None)
    finally:
        conn.close()


@pytest.fixture
def make(tmp_path):
    """Fabrique d'Engine sur faux processus. `make(cfg=None, **options)` ; `make.root` = dossier modeles."""
    engines: list[Engine] = []
    folder = tmp_path / "node"
    root = folder / "models"

    def build(cfg: dict | None = None, **options) -> Engine:
        settings = {
            "runner_factory": lambda path: Runner([sys.executable, str(FAKE), "gen"], ENV),
            "embed_runner_factory": lambda python, path: Runner([sys.executable, str(FAKE), "embed"], ENV),
            "load_timeout_s": TIMEOUT,
            "ram_bytes": lambda: BIG_RAM,
            "decision_pythons": {"mlx": sys.executable, "mlxvlm": sys.executable},
            "decision_probe": lambda path: {"ok": False, "error": "pas un modele de decision"},
            "config_path": folder / "config.json",
        }
        settings.update(options)
        engine = Engine(Config(models_dir=root, **(cfg or {})), **settings)
        engines.append(engine)
        return engine

    build.root = root
    yield build
    for engine in engines:
        engine.shutdown()


def wait_chat(engine: Engine) -> None:
    assert engine.wait_loaded(TIMEOUT)


def wait_embed(engine: Engine) -> None:
    thread = engine._embed_thread
    if thread is not None:
        thread.join(TIMEOUT)
    assert not engine._embed_loading


def embed_loaded(make, cfg: dict | None = None, **options) -> Engine:
    engine = make(cfg, **options)
    embed_model(make.root / "emb")
    engine.load("emb")
    wait_embed(engine)
    assert engine.embedder.state == "ready"
    return engine


# (a) reconnaissance ---------------------------------------------------------------------------


def test_is_embeddings_by_modules_json(tmp_path):
    assert models.is_embeddings(embed_model(tmp_path / "a"))


def test_is_embeddings_by_pooling_config_alone_is_complete(tmp_path):
    folder = embed_model(tmp_path / "b", modules=False)
    assert models.is_embeddings(folder)
    assert models.embeddings_refusal(folder) is None


def test_folder_with_neither_marker_is_not_embeddings(tmp_path):
    folder = chat_model(tmp_path / "c")
    assert not models.is_embeddings(folder)
    assert models.embeddings_refusal(folder) is None


def test_refusal_when_a_pooling_config_is_missing(tmp_path):
    message = models.embeddings_refusal(embed_model(tmp_path / "d", pooling=False))
    assert message is not None
    assert "1_Pooling/config.json" in message and "manque" in message


def test_no_refusal_when_complete(tmp_path):
    assert models.embeddings_refusal(embed_model(tmp_path / "e")) is None


def test_broken_modules_json_refuses_nothing(tmp_path):
    folder = embed_model(tmp_path / "f", pooling=False)
    (folder / "modules.json").write_text("{pas du json", encoding="utf-8")
    assert models.is_embeddings(folder)
    assert models.embeddings_refusal(folder) is None


def test_scan_reports_the_kind(make, tmp_path):
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    items = {item["id"]: item for item in models.scan(make.root)}
    assert items["emb"]["kind"] == "embeddings"
    assert items["chat"]["kind"] is None


# (b) chat et embeddings cote a cote -----------------------------------------------------------


def test_chat_and_embeddings_live_side_by_side(make):
    engine = make()
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    engine.load("chat")
    wait_chat(engine)
    engine.load("emb")
    wait_embed(engine)
    state = engine.state()
    assert state["model"] == "chat" and state["runner"] == "ready"
    assert state["embeddings"]["model"] == "emb" and state["embeddings"]["state"] == "ready"
    listed = engine.models()
    assert [item["id"] for item in listed] == ["chat", "emb"]
    assert listed[1]["kind"] == "embeddings" and "kind" not in listed[0]


def test_unload_embeddings_keeps_the_chat(make):
    engine = make()
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    engine.load("chat")
    wait_chat(engine)
    engine.load("emb")
    wait_embed(engine)
    engine.unload("embeddings")
    assert engine.embedder is None and engine.embeddings_id is None
    assert engine.config.embeddings_model is None
    assert engine.state()["embeddings"] is None
    assert engine.runner.state == "ready"


def test_unload_chat_keeps_the_embeddings(make):
    engine = make()
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    engine.load("chat")
    wait_chat(engine)
    engine.load("emb")
    wait_embed(engine)
    engine.unload()
    assert engine.runner is None
    assert engine.embedder.state == "ready"
    assert [item["id"] for item in engine.models()] == ["emb"]


def test_second_embeddings_model_replaces_the_first(make):
    engine = make()
    chat_model(make.root / "chat")
    embed_model(make.root / "emb1")
    embed_model(make.root / "emb2")
    engine.load("chat")
    wait_chat(engine)
    engine.load("emb1")
    wait_embed(engine)
    first = engine.embedder
    engine.load("emb2")
    wait_embed(engine)
    assert not first.alive
    assert engine.embeddings_id == "emb2" and engine.embedder.state == "ready"
    assert engine.model_id == "chat" and engine.runner.state == "ready"


# (c) HTTP /v1/embeddings ----------------------------------------------------------------------


def test_single_string_input_gives_the_openai_shape(make, serve):
    base = serve(embed_loaded(make))
    status, obj = call(base, "POST", "/v1/embeddings", {"input": "bonjour le monde"})
    assert status == 200
    assert obj == {
        "object": "list",
        "data": [{"object": "embedding", "index": 0, "embedding": [16.0, 0.0, 0.0, 1.0]}],
        "model": "emb",
        "usage": {"prompt_tokens": 3, "total_tokens": 3},
    }


def test_list_input_gives_one_vector_per_text(make, serve):
    base = serve(embed_loaded(make))
    status, obj = call(base, "POST", "/v1/embeddings", {"input": ["a b", "cccc"]})
    assert status == 200
    assert [item["index"] for item in obj["data"]] == [0, 1]
    assert obj["data"][1]["embedding"] == [4.0, 0.0, 0.0, 1.0]
    assert obj["usage"] == {"prompt_tokens": 3, "total_tokens": 3}


TEXT = "bonjour le monde"


def unpack(encoded: str, size: int) -> list[float]:
    return list(struct.unpack(f"<{size}f", base64.b64decode(encoded)))


def test_base64_single_string_is_float32_little_endian(make, serve):
    base = serve(embed_loaded(make))
    _, plain = call(base, "POST", "/v1/embeddings", {"input": TEXT})
    status, obj = call(base, "POST", "/v1/embeddings", {"input": TEXT, "encoding_format": "base64"})
    assert status == 200
    assert isinstance(obj["data"][0]["embedding"], str)
    assert unpack(obj["data"][0]["embedding"], 4) == [16.0, 0.0, 0.0, 1.0]
    assert obj["data"][0]["index"] == 0 and obj["data"][0]["object"] == "embedding"
    assert obj["model"] == plain["model"] and obj["usage"] == plain["usage"]


def test_base64_list_gives_one_string_per_text_in_order(make, serve):
    base = serve(embed_loaded(make))
    payload = {"input": ["a b", "cccc"], "encoding_format": "base64"}
    status, obj = call(base, "POST", "/v1/embeddings", payload)
    assert status == 200
    assert [item["index"] for item in obj["data"]] == [0, 1]
    assert unpack(obj["data"][0]["embedding"], 4) == [3.0, 0.0, 0.0, 1.0]
    assert unpack(obj["data"][1]["embedding"], 4) == [4.0, 0.0, 0.0, 1.0]


def test_explicit_float_is_the_default_answer(make, serve):
    base = serve(embed_loaded(make))
    _, plain = call(base, "POST", "/v1/embeddings", {"input": TEXT})
    status, obj = call(base, "POST", "/v1/embeddings", {"input": TEXT, "encoding_format": "float"})
    assert status == 200 and obj == plain


def test_no_embeddings_model_is_503(make, serve):
    base = serve(make())
    status, obj = call(base, "POST", "/v1/embeddings", {"input": "x"})
    assert status == 503 and obj["error"]["type"] == "no_model_loaded"


@pytest.mark.parametrize(
    "payload",
    [
        {"input": 5},
        {"input": ""},
        {"input": []},
        {"input": ["ok", 3]},
        {"input": ["a"] * 257},
        {"input": "x", "encoding_format": "int8"},
        None,
    ],
)
def test_invalid_body_is_400(make, serve, payload):
    base = serve(embed_loaded(make))
    status, obj = call(base, "POST", "/v1/embeddings", payload)
    assert status == 400 and obj["error"]["type"] == "invalid_request_error"


def test_runner_error_is_500_and_the_process_goes_on(make, serve):
    base = serve(embed_loaded(make))
    status, obj = call(base, "POST", "/v1/embeddings", {"input": "boom"})
    assert status == 500 and obj["error"]["type"] == "runner_error"
    status, obj = call(base, "POST", "/v1/embeddings", {"input": "ok"})
    assert status == 200 and obj["data"][0]["embedding"][0] == 2.0


def test_api_key_applies_to_embeddings(make, serve):
    base = serve(embed_loaded(make, cfg={"api_key": "secret"}))
    status, _ = call(base, "POST", "/v1/embeddings", {"input": "x"})
    assert status == 401
    status, _ = call(base, "POST", "/v1/embeddings", {"input": "x"}, {"Authorization": "Bearer secret"})
    assert status == 200


# (d) controle de taille, somme des deux ------------------------------------------------------


@pytest.mark.parametrize("ordre", ["chat-puis-emb", "emb-puis-chat"])
def test_size_counts_both_models(make, ordre):
    engine = make(ram_bytes=lambda: 10000)
    chat_model(make.root / "chat", weights=5000)
    embed_model(make.root / "emb", weights=5000)
    if ordre == "chat-puis-emb":
        engine.load("chat")
        wait_chat(engine)
        with pytest.raises(TooLarge):
            engine.load("emb")
        assert engine.embedder is None
        engine.load("emb", force=True)
        wait_embed(engine)
        assert engine.embedder.state == "ready"
    else:
        engine.load("emb")
        wait_embed(engine)
        with pytest.raises(TooLarge):
            engine.load("chat")
        assert engine.runner is None
        engine.load("chat", force=True)
        wait_chat(engine)
        assert engine.runner.state == "ready"


# (e) second Python absent ---------------------------------------------------------------------


def test_missing_mlxvlm_python_is_refused_422(make, serve):
    engine = make(decision_pythons={"mlx": sys.executable})
    embed_model(make.root / "emb")
    with pytest.raises(EmbeddingsBackendMissing) as info:
        engine.load("emb")
    assert info.value.type == "embeddings_backend_not_installed"
    status, obj = call(serve(engine), "POST", "/admin/load", {"model": "emb"})
    assert status == 422 and obj["error"]["type"] == "embeddings_backend_not_installed"


# (f) 1_Pooling manquant -----------------------------------------------------------------------


def test_incomplete_model_is_refused_422(make, serve):
    engine = make()
    embed_model(make.root / "emb", pooling=False)
    status, obj = call(serve(engine), "POST", "/admin/load", {"model": "emb"})
    assert status == 422 and obj["error"]["type"] == "embeddings_model_incomplete"
    assert "1_Pooling/config.json" in obj["error"]["message"]


# (g) master en mode replica : rien n'est propage, /v1/embeddings reste local -------------------


def test_master_never_propagates_embeddings(make, serve, monkeypatch):
    engine = make(cfg={"mode": "replica", "role": "master", "cluster_secret": "ab" * 32})
    sent = []
    monkeypatch.setattr(engine.fleet, "propagate", lambda *args, **kwargs: sent.append("propagate"))
    monkeypatch.setattr(engine.fleet, "refuse", lambda *args, **kwargs: sent.append("refuse"))
    embed_model(make.root / "emb")
    engine.load("emb")
    wait_embed(engine)
    assert sent == []
    status, obj = call(serve(engine), "POST", "/v1/embeddings", {"input": "x"})
    assert status == 200 and obj["model"] == "emb"


# (h) shutdown ----------------------------------------------------------------------------------


def test_shutdown_stops_both_processes(make):
    engine = make()
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    engine.load("chat")
    wait_chat(engine)
    engine.load("emb")
    wait_embed(engine)
    chat, embedder = engine.runner, engine.embedder
    engine.shutdown()
    assert not chat.alive and not embedder.alive


# (i) autoload ----------------------------------------------------------------------------------


def test_autoload_reloads_both(make):
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    engine = make(cfg={"model": "chat", "embeddings_model": "emb"})
    engine.startup()
    wait_chat(engine)
    wait_embed(engine)
    assert engine.runner.state == "ready"
    assert engine.embedder.state == "ready"


def test_autoload_refusal_is_recorded_as_embeddings_error(make):
    embed_model(make.root / "emb", pooling=False)
    engine = make(cfg={"embeddings_model": "emb"})
    engine.startup()
    assert engine.embedder is None
    embeddings = engine.state()["embeddings"]
    assert embeddings["state"] == "error" and "1_Pooling/config.json" in embeddings["error"]


# (j) /admin/unload avec un genre ---------------------------------------------------------------


def test_admin_unload_by_kind(make, serve):
    engine = make()
    chat_model(make.root / "chat")
    embed_model(make.root / "emb")
    engine.load("chat")
    wait_chat(engine)
    engine.load("emb")
    wait_embed(engine)
    base = serve(engine)
    assert call(base, "POST", "/admin/unload", {"kind": "bogus"})[0] == 400
    status, obj = call(base, "POST", "/admin/unload", {"kind": "embeddings"})
    assert status == 200 and obj == {"status": "absent"}
    assert engine.embedder is None and engine.runner.state == "ready"
    status, obj = call(base, "POST", "/admin/unload")
    assert status == 200 and obj == {"status": "absent"}
    assert engine.runner is None
    assert call(base, "POST", "/admin/unload", {"kind": "chat"})[0] == 200


# (k) requetes en cours de l'embedder dans l'etat -------------------------------------------------


def test_state_counts_the_embeddings_requests_in_progress(make):
    engine = embed_loaded(make)
    assert engine.state()["embeddings"]["active"] == 0
    busy = {"active": 2, "waiting": 1, "prefill": None, "decode_tokens": 0, "tps": None}
    prop = mock.PropertyMock(return_value=busy)
    with mock.patch.object(type(engine.embedder), "activity", new_callable=lambda: prop):
        assert engine.state()["embeddings"]["active"] == 3


def test_state_without_embedder_counts_zero(make):
    embed_model(make.root / "emb", pooling=False)
    engine = make(cfg={"embeddings_model": "emb"})
    engine.startup()
    assert engine.state()["embeddings"]["active"] == 0
