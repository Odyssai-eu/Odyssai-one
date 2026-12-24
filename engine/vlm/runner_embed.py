"""Embeddings runner: same JSONL protocol as the other runners (engine/vendor/runner.py).

Launched by the second embedded Python (the one that carries mlx-vlm and mlx-embeddings). The supervisor
drives it
like an ordinary runner: same queue, same `stop`. One request at a time, in order.

Environment:
    RUNNER_MODEL    local folder of the embeddings model (required)

Input (stdin), one JSON line per command:
    {"cmd": "gen", "id": "...", "input": ["text", ...]}
    {"cmd": "stop"}
    (cancel and unknown commands: ignored; non-JSON line: ignored)

Output (stdout, one JSON line per event, nothing else):
    {"event": "ready", "kind": "embeddings", "dim": N}
    {"event": "done", "id": "...", "embeddings": [[float, ...], ...], "prompt_tokens": N}
    {"event": "error", "id": "...", "error": "..."}
    {"event": "bye"}

The vectors are already pooled and normalized by the library: no pooling is recomputed here.
The mlx imports are done in MlxEmbeddingsBackend: this module can be imported with the standard library only.
"""

import json
import os
import sys
from pathlib import Path

# Texts per batch passed to the library.
BATCH = 8
# Length cap when the model does not announce one.
MAX_LENGTH_CAP = 8192
DEFAULT_POSITIONS = 514
# Cap on the MLX free-buffer cache, as in runner_vlm.py. Each batch has its own length,
# hence its own buffers: without a cap MLX keeps them all. Measured 2026-12-17, bge-m3 (1.1 GB),
# 80 requests: 15.8 GB of cache without a cap, 3.4 GB at most with one, same sum of vectors.
CACHE_MLX_MAX = 2 * 1024**3


def serve(backend, stdin, stdout, stderr) -> int:
    """Load the model, announce the dimension, then process commands one by one. Returns the exit code."""
    try:
        backend.load()
        dim = len(backend.embed(["ok"])[0])
    except Exception as err:
        _note(stderr, f"startup impossible ({type(err).__name__}): {_one_line(err)}")
        return 1
    _emit(stdout, {"event": "ready", "kind": "embeddings", "dim": dim})
    for line in stdin:
        if not line.strip():
            continue
        try:
            req = json.loads(line)
        except ValueError:
            _note(stderr, "line ignored (not JSON)")
            continue
        if not isinstance(req, dict):
            _note(stderr, "line ignored (not a JSON object)")
            continue
        cmd = req.get("cmd")
        if cmd == "stop":
            _emit(stdout, {"event": "bye"})
            return 0
        if cmd == "gen":
            _generate(backend, req, stdout)
        else:
            _note(stderr, f"command ignored: {cmd!r}")
    return 0


def _generate(backend, req: dict, stdout) -> None:
    """Process a `gen`: exactly one terminal event, `done` or `error`. The process stays alive."""
    rid = req.get("id")
    try:
        text_list = req.get("input")
        if not isinstance(text_list, list) or not all(isinstance(t, str) for t in text_list):
            raise ValueError("input: list of strings expected")
        vectors = backend.embed(text_list)
        tokens = backend.prompt_tokens(text_list)
    except Exception as err:
        _emit(stdout, {"event": "error", "id": rid, "error": _one_line(err)})
        return
    _emit(stdout, {"event": "done", "id": rid, "embeddings": vectors, "prompt_tokens": tokens})


def _emit(stdout, event: dict) -> None:
    stdout.write(json.dumps(event) + "\n")
    stdout.flush()


def _note(stderr, message: str) -> None:
    stderr.write(f"runner_embed: {message}\n")
    stderr.flush()


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


class MlxEmbeddingsBackend:
    """mlx-embeddings engine: model loading, vectors, token counting.

    mlx imports are inside the methods: the module stays importable without mlx.
    """

    def __init__(self, folder: str):
        self.folder = folder
        self.model_ref = None
        self.tok = None
        self.length_cap = None

    def load(self) -> None:
        import mlx.core as mx
        from mlx_embeddings import load

        mx.set_cache_limit(CACHE_MLX_MAX)
        self.model_ref, self.tok = load(self.folder)
        positions = getattr(self.model_ref.config, "max_position_embeddings", DEFAULT_POSITIONS)
        self.length_cap = min(positions - 2, MAX_LENGTH_CAP)

    def embed(self, text_list: list[str]) -> list[list[float]]:
        """Vectors (one per text, in order), in batches of `BATCH`."""
        import mlx.core as mx
        from mlx_embeddings import generate

        vectors: list[list[float]] = []
        for start_at in range(0, len(text_list), BATCH):
            lot = text_list[start_at : start_at + BATCH]
            out = generate(self.model_ref, self.tok, lot, max_length=self.length_cap)
            vectors.extend(mx.astype(out.text_embeds, mx.float32).tolist())
        return vectors

    def prompt_tokens(self, text_list: list[str]) -> int:
        """Sum of the real tokens of each text, with the tokenizer returned by `load`."""
        encode = self.tok.encode if hasattr(self.tok, "encode") else self.tok._tokenizer.encode
        return sum(len(encode(text_)) for text_ in text_list)


def main() -> int:
    model_ref = os.environ.get("RUNNER_MODEL", "")
    if not model_ref:
        sys.stderr.write("runner_embed: RUNNER_MODEL missing (local model folder required)\n")
        return 2
    if not Path(model_ref).is_dir():
        sys.stderr.write(f"runner_embed: RUNNER_MODEL is not a folder: {model_ref}\n")
        return 2
    # stdout is reserved for the protocol: file descriptor 1 goes to stderr.
    protocole = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(MlxEmbeddingsBackend(model_ref), sys.stdin, protocole, sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
