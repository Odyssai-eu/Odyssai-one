"""Runner d'embeddings (engine/vlm/runner_embed.py) : protocole JSONL, sans mlx ni modele.

`serve` lit un stdin de test et ecrit sur un stdout de test. Le faux moteur rend des vecteurs fixes.
"""

import io
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from vlm import runner_embed

EMBED = Path(runner_embed.__file__)


class FakeBackend:
    """Faux moteur : `boom` dans les textes leve une erreur ; un vecteur par texte."""

    def __init__(self, load_error=None):
        self.load_error = load_error

    def load(self):
        if self.load_error is not None:
            raise self.load_error

    def embed(self, textes):
        if "boom" in textes:
            raise RuntimeError("moteur en panne")
        return [[float(len(t)), 0.0, 0.0, 1.0] for t in textes]

    def prompt_tokens(self, textes):
        return sum(len(t.split()) for t in textes)


def run(backend, lines):
    stdout, stderr = io.StringIO(), io.StringIO()
    stdin = io.StringIO("".join(line + "\n" for line in lines))
    code = runner_embed.serve(backend, stdin, stdout, stderr)
    events = [json.loads(line) for line in stdout.getvalue().splitlines()]
    return code, events, stderr.getvalue()


def test_ready_announces_kind_and_dimension():
    code, events, _ = run(FakeBackend(), [json.dumps({"cmd": "stop"})])
    assert code == 0
    assert events[0] == {"event": "ready", "kind": "embeddings", "dim": 4}


def test_gen_returns_done_then_stop_says_bye():
    gen = {"cmd": "gen", "id": "r1", "input": ["un deux", "trois"]}
    code, events, _ = run(FakeBackend(), [json.dumps(gen), json.dumps({"cmd": "stop"})])
    assert code == 0
    assert events[1] == {
        "event": "done",
        "id": "r1",
        "embeddings": [[7.0, 0.0, 0.0, 1.0], [5.0, 0.0, 0.0, 1.0]],
        "prompt_tokens": 3,
    }
    assert events[2] == {"event": "bye"}
    assert len(events) == 3


def test_backend_error_is_an_error_event_and_the_process_goes_on():
    lines = [
        json.dumps({"cmd": "gen", "id": "r1", "input": ["boom"]}),
        json.dumps({"cmd": "gen", "id": "r2", "input": ["ok"]}),
    ]
    code, events, _ = run(FakeBackend(), lines)
    assert code == 0
    assert events[1] == {"event": "error", "id": "r1", "error": "moteur en panne"}
    assert events[2]["event"] == "done" and events[2]["id"] == "r2"
    assert len(events) == 3


def test_eof_exits_zero_without_bye():
    code, events, _ = run(FakeBackend(), [])
    assert code == 0
    assert events == [{"event": "ready", "kind": "embeddings", "dim": 4}]


def test_bad_lines_and_unknown_commands_are_ignored():
    lines = [
        "pas du json",
        "[1, 2]",
        json.dumps({"cmd": "cancel", "id": "r1"}),
        json.dumps({"cmd": "inconnue"}),
        json.dumps({"cmd": "gen", "id": "r2", "input": "pas une liste"}),
        json.dumps({"cmd": "stop"}),
    ]
    code, events, stderr = run(FakeBackend(), lines)
    assert code == 0
    assert events[1] == {"event": "error", "id": "r2", "error": "input : liste de chaines attendue"}
    assert events[-1] == {"event": "bye"}
    assert "ligne ignoree" in stderr and "commande ignoree" in stderr


def test_load_failure_exits_one_with_a_message_on_stderr():
    code, events, stderr = run(FakeBackend(load_error=OSError("poids absents")), [])
    assert code == 1
    assert events == []
    assert "demarrage impossible" in stderr and "poids absents" in stderr


def test_module_imports_without_running_anything():
    namespace = runpy.run_path(str(EMBED), run_name="controle")
    assert callable(namespace["serve"])


def test_prompt_tokens_counts_with_a_plain_tokenizer():
    class Plain:
        def encode(self, texte):
            return texte.split()

    backend = runner_embed.MlxEmbeddingsBackend("/inexistant")
    backend.tok = Plain()
    assert backend.prompt_tokens(["a b", "c"]) == 3


def test_prompt_tokens_uses_the_wrapped_tokenizer():
    class Inner:
        def encode(self, texte):
            return texte.split()

    class Wrapper:
        _tokenizer = Inner()

    backend = runner_embed.MlxEmbeddingsBackend("/inexistant")
    backend.tok = Wrapper()
    assert backend.prompt_tokens(["a b", "c"]) == 3


def test_load_caps_the_mlx_buffer_cache_before_loading(monkeypatch):
    # Sans plafond, le cache de tampons de MLX grandit a chaque longueur de lot (17 Go pour bge-m3).
    appels = []
    core = ModuleType("mlx.core")
    core.set_cache_limit = lambda octets: appels.append(("plafond", octets))
    mlx = ModuleType("mlx")
    mlx.core = core
    lib = ModuleType("mlx_embeddings")

    def load(dossier):
        appels.append(("load", dossier))
        return SimpleNamespace(config=SimpleNamespace(max_position_embeddings=8194)), object()

    lib.load = load
    for nom, module in (("mlx", mlx), ("mlx.core", core), ("mlx_embeddings", lib)):
        monkeypatch.setitem(sys.modules, nom, module)

    backend = runner_embed.MlxEmbeddingsBackend("/modele")
    backend.load()
    assert appels == [("plafond", 2 * 1024**3), ("load", "/modele")]
    assert backend.longueur_max == 8192
