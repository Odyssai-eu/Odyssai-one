# CLAUDE.md — Odyssai-one

Single-node Python MLX engine in a macOS menu bar app, distributed as a Developer ID signed and notarized dmg to
external users. Three modes: normal, replica, decision.

## Architecture (decided on 2026-11-27, panel of 3 + three probes)

At most four processes on a Mac (the last one is optional):

1. **The Swift app** (`app/`): menu bar, starts and monitors the server, performs no inference.
2. **The server** (`engine/one/`): Python, standard library only for HTTP (no FastAPI,
   no pydantic). Translates HTTP into JSONL for the runner, filters think tags, holds the state.
3. **The runner**: loads the model, generates. Only one lives at a time, two runners possible:
   `engine/vendor/runner.py` (mlx-lm, first Python, `MLX_WORLD_SIZE=1`) by default, and
   `engine/vlm/runner_vlm.py` (mlx-vlm, second Python `ODYSSAI_ONE_PYTHON_MLXVLM`) for a model whose
   folder contains `drafter/config.json`. Rule: a drafter is a property of the model, with no load
   setting or association table.
4. **The embeddings process** (at most one, optional): `engine/vlm/runner_embed.py`, started by the
   second Python (the mlx-vlm one), same JSONL protocol and same supervisor as the runner. An embeddings
   model is recognized by `modules.json` or `1_Pooling/config.json` (`models.is_embeddings`); it
   stays local (never propagated to replicas, never relayed); the size check covers the sum of the
   chat model and the loaded embeddings model.

Measured facts (Qwen3-0.6B-4bit, MacBook M5): the runner runs alone without an orchestrator; it returns
parsed tool calls in the `done` event and lets raw think tags through in the tokens;
it costs about 290 MB above the weights. A standalone Python + mlx signs in hardened runtime without
entitlement.

## Rules

- **`engine/vendor/` is Odyssai-one code.** It contains the mlx-lm runner (`runner.py`), the
  think tag table (`think.py`), the model adjustments (`mlx_models/`, `patches/`) and the decision
  server (`decision/`). It is fixed here and tested here. Origin: taken from OdyssAI-X@2ce345f on
  2026-11-30; the original repo has been frozen since, there is no more synchronization.
  `think.py` is a source file, no longer a generated file. `engine/one/` writes no tag
  table. The folder remains excluded from ruff (`extend-exclude` in `pyproject.toml`): reformatting
  5,000 lines would drown the history.
- **No distributed.** No tensor/pipeline parallel, no JACCL, no RDMA, no SSH between machines.
- **The server imports neither mlx nor transformers.** Only the runner loads them: RAM outside weights stays
  that of the runner.
- **The runner serves one request at a time** by default (`RUNNER_BATCH=0`); the server queues requests. With the `batch` setting ("Continuous batching", false by default) the mlx-lm runner handles 8 concurrently (`RUNNER_BATCH=1`), without a drafter; the master imposes its mode on the replicas.
- **No test loads a model.** Tests drive a fake runner that speaks the same JSONL.
- **Decision media.** `/v1/systemone` and `/v1/evaluate` take `images` (d1-2B, d1-Omni) and `audio` (d1-Omni: WAV, MP3, FLAC),
  base64 only. What the loaded model reads is in `vision` and `audio` of `/v1/models`. No video field: send frames as `images`.
- **No Rust.** Measurement done, it brings nothing here.
- Version in `VERSION`, visible in the app; build according to the `build` skill.
- Conventional Commits commits, no emoji, no Co-Authored-By line.
- Difficulty in Fibonacci points, never in time.

## Runner protocol

Input, one JSON line per command:
`{"cmd":"gen","id":"…","messages":[…],"tools":[…],"max_tokens":N}`, `{"cmd":"stop"}`.

Output: `{"event":"ready",…}`, `{"event":"token","id":"…","text":"…"}`, `{"event":"progress",…}`,
`{"event":"done","id":"…","finish_reason":"…","tool_calls":[…],"ntoks":N,"prompt_tokens":N,"tps":F}`,
`{"event":"bye"}`. The detail is in the header of `engine/vendor/runner.py`.
