"""Embeddings runner (engine/vlm/runner_embed.py): JSONL protocol, without mlx or model.

`serve` reads a test stdin and writes to a test stdout. The fake engine returns fixed vectors.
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
    """Fake engine: `boom` in the texts raises an error; one vector per text."""

    def __init__(self, load_error=None):
        self.load_error = load_error

    def load(self):
        if self.load_error is not None:
            raise self.load_error

    def embed(self, text_list):
        if "boom" in text_list:
            raise RuntimeError("engine down")
        return [[float(len(t)), 0.0, 0.0, 1.0] for t in text_list]

    def prompt_tokens(self, text_list):
        return sum(len(t.split()) for t in text_list)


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
    gen = {"cmd": "gen", "id": "r1", "input": ["one two", "three"]}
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
    assert events[1] == {"event": "error", "id": "r1", "error": "engine down"}
    assert events[2]["event"] == "done" and events[2]["id"] == "r2"
    assert len(events) == 3


def test_eof_exits_zero_without_bye():
    code, events, _ = run(FakeBackend(), [])
    assert code == 0
    assert events == [{"event": "ready", "kind": "embeddings", "dim": 4}]


def test_bad_lines_and_unknown_commands_are_ignored():
    lines = [
        "not json",
        "[1, 2]",
        json.dumps({"cmd": "cancel", "id": "r1"}),
        json.dumps({"cmd": "inconnue"}),
        json.dumps({"cmd": "gen", "id": "r2", "input": "not a list"}),
        json.dumps({"cmd": "stop"}),
    ]
    code, events, stderr = run(FakeBackend(), lines)
    assert code == 0
    assert events[1] == {"event": "error", "id": "r2", "error": "input: list of strings expected"}
    assert events[-1] == {"event": "bye"}
    assert "line ignored" in stderr and "command ignored" in stderr


def test_load_failure_exits_one_with_a_message_on_stderr():
    code, events, stderr = run(FakeBackend(load_error=OSError("weights missing")), [])
    assert code == 1
    assert events == []
    assert "startup impossible" in stderr and "weights missing" in stderr


def test_module_imports_without_running_anything():
    namespace = runpy.run_path(str(EMBED), run_name="controle")
    assert callable(namespace["serve"])


def test_prompt_tokens_counts_with_a_plain_tokenizer():
    class Plain:
        def encode(self, text_):
            return text_.split()

    backend = runner_embed.MlxEmbeddingsBackend("/inexistant")
    backend.tok = Plain()
    assert backend.prompt_tokens(["a b", "c"]) == 3


def test_prompt_tokens_uses_the_wrapped_tokenizer():
    class Inner:
        def encode(self, text_):
            return text_.split()

    class Wrapper:
        _tokenizer = Inner()

    backend = runner_embed.MlxEmbeddingsBackend("/inexistant")
    backend.tok = Wrapper()
    assert backend.prompt_tokens(["a b", "c"]) == 3


def test_load_caps_the_mlx_buffer_cache_before_loading(monkeypatch):
    # Without a cap, the MLX buffer cache grows with every batch length (17 GB for bge-m3).
    found_calls = []
    core = ModuleType("mlx.core")
    core.set_cache_limit = lambda octets: found_calls.append(("cap", octets))
    mlx = ModuleType("mlx")
    mlx.core = core
    lib = ModuleType("mlx_embeddings")

    def load(folder):
        found_calls.append(("load", folder))
        return SimpleNamespace(config=SimpleNamespace(max_position_embeddings=8194)), object()

    lib.load = load
    for name_, module in (("mlx", mlx), ("mlx.core", core), ("mlx_embeddings", lib)):
        monkeypatch.setitem(sys.modules, name_, module)

    backend = runner_embed.MlxEmbeddingsBackend("/model")
    backend.load()
    assert found_calls == [("cap", 2 * 1024**3), ("load", "/model")]
    assert backend.length_cap == 8192
