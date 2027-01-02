<img src="assets/AppIcon-1024.png" width="128" alt="Odyssai-one icon">

# Odyssai-one

An MLX inference engine for the Mac, as a menu bar app. Pick a mode and a model, and the app serves an endpoint
compatible with the OpenAI and Anthropic APIs. Several Macs can serve the same model behind one address.

<img src="assets/overview.png" width="800" alt="Odyssai-one, Overview tab: a model loaded and its live activity">

Each Mac holds the whole model: Odyssai-one does not split a model across Macs. Its predecessor, OdyssAI-X, did;
it is archived, and Odyssai-one replaces it.

## Install

Requires macOS 14 or later on Apple silicon.

Download the notarized `Odyssai-one-<version>.dmg` from the
[latest release](https://github.com/Odyssai-eu/Odyssai-one/releases/latest) and drag **Odyssai-one** to
Applications. Python, MLX, mlx-lm and mlx-vlm are inside the app. Only the external engines (Splash, fermion) are
installed separately, for the models that need them.

## Modes

| Mode | What the Mac does |
|---|---|
| normal | loads a model and serves it |
| replica | several Macs serve the same model behind a master, which copies the model to them |
| decision | serves a decision model (classification, routing) |

### Replica

Turn on Replica mode on each Mac, with a single master. The master shows an 8-digit pairing code to enter on the
others; the Macs find each other over Bonjour on the local network. Loading a model on the master is enough: it
sends the model to the replicas, which load it. Clients only call the master, which spreads the requests over the
Macs that are ready.

## Models

There is no catalogue and no download from Hugging Face: the app serves the models it finds in a folder,
`~/odyssai-one/models` by default (or `<ODYSSAI_ONE_HOME>/models` when that variable is set), with one folder per
model or per publisher. The folder can be changed in the settings without a restart, and is created if missing. In
replica mode, a Mac receives the model from its master.

The content of the model folder decides which engine runs it, with nothing to set:

| Model | Engine | Requests at once per Mac |
|---|---|---|
| text, MLX format | mlx-lm | 1, or 8 with the "Continuous batching" setting |
| reads images, or has a `drafter/` | mlx-vlm | 1 |
| supported by Splash, when Splash is installed (see below) | Splash (external) | 4, or the value in `splash.json` |
| Neutrino-2 | fermion (external) | 1 |
| embeddings | a separate process, next to the chat model | |

With "Continuous batching", mlx-lm also serves models with images or a drafter, without the images or the drafter.
A model that mlx-lm does not know ignores this setting.

### Supported models

A model loads when its architecture (`model_type` in `config.json`) is known to one of the engines and it fits in the
memory of the Mac. It must be in MLX format; GGUF files only go through Splash.

**Loaded and checked with Odyssai-one**

| Model | Use | Engine |
|---|---|---|
| Qwen4-35B-A3B | text, images | mlx-vlm, or Splash (GGUF) |
| Gemma 4 E4B | text, with a drafter | mlx-vlm |
| LFM3-1.7B | text, with a DSpark drafter | mlx-vlm |
| Nanbeige4.3 | text, with a DFlash2 drafter | mlx-vlm |
| DeepSeek-OCR, Unlimited-OCR-2, GLM-OCR | text from images | mlx-vlm |
| Neutrino-2 | text | fermion |
| `LiquidAI/d1-2B-MLX-fp16` | decisions, text and images | decision mode |
| `LiquidAI/d1-Omni-2B-MLX-fp16` | decisions, text, images and audio | decision mode |
| d3-mini (vLLM Semantic Router) | decisions | decision mode |
| bge-m3 | embeddings | embeddings process |

**Main families the engines know**

These architectures are in the app. Not every model of each family has been tried here.

| Use | Families |
|---|---|
| text | Qwen 2 to 4, Llama, Mistral and Ministral, Gemma 2 to 4, DeepSeek V3 to V4.1, GLM 4 and 5, Kimi K2.5, K3 and Linear, MiniMax M3, Hunyuan (Hy3, Hy4), LFM2 and LFM3, gpt-oss, Phi-3, Granite, Nemotron-H, OLMo 3, ERNIE 4.5 and 5.5, Ling (Bailing), Laguna, MiMo V2, Seed-OSS, SmolLM3, Step 3.5, EXAONE 4, Command (Cohere 2), LongCat Flash, Muse |
| images | Qwen2.5-VL, Qwen3-VL, Qwen3.5, Qwen4, Gemma 3 and 4, LFM2-VL and LFM3-VL, Mistral 3, Pixtral, Llama 3.2 Vision and Llama 4, GLM-4V, InternVL, Kimi-VL, MiniCPM-V 4.6 and 4.7, Molmo 2, Idefics 3, SmolVLM, Phi-4 multimodal, Granite Vision, Inkling 2, Flint |
| documents (OCR) | DeepSeek-OCR, dots.ocr, GLM-OCR, PaddleOCR-VL, GOT-OCR, Granite Docling |
| decisions | d1, d3, Vela 3.0, Clef and Clef-Flash, Eikos |
| embeddings | BERT, XLM-RoBERTa (bge-m3), ModernBERT, Qwen3, Gemma 3 |
| through Splash | Qwen3.5-122B-A10B, Qwen3.6-35B-A3B, Qwen3.8-27B, Qwen3.8-Flash-Next, Qwen4-35B-A3B, Flint, Inkling 2 Mini |

Clef and the first d1 models do not declare their format: add a `decision_config.json` to the model folder, with
`{"prompt_version": "clef-v1", "readout": "clef-joint-head"}` or `{"prompt_version": "d1-v1", "readout": "d1-answer-slot"}`.

The full lists are those of the versions inside the app:
[mlx-lm 0.32.2](https://github.com/ml-explore/mlx-lm/tree/v0.32.2/mlx_lm/models),
[mlx-vlm](https://github.com/Neywa-Labs/mlx-vlm/tree/f7fcdbe30c6258aee2c4cc0455f61ecfa0bd3c0d/mlx_vlm/models) and
[the architectures Odyssai-one adds](engine/vendor/mlx_models).

Not supported: the decision models Julia-1 and CLM, which need PyTorch (not in the app), and models quantized for vLLM
(FP8, compressed-tensors) in several families. Load an MLX conversion instead.

### Splash

When `splash` is installed, a model goes through it if its family is supported and its DFlash2 draft is on disk, or
if its `splash.json` names a Hub model. Otherwise it stays on the engines inside the app. `ODYSSAI_ONE_SPLASH` gives
an explicit path to the launcher, or `off` to disable it. A `splash.json` file in the model folder sets how it is
served, for example:

```json
{"model": "OWNER/REPO:VARIANT", "serve": ["--max-context", "47K"]}
```

`model` is optional: it names a Hub model already in the Mac's Hugging Face cache, served instead of the weights in
the folder.

### Neutrino-2

**Powered by Neutrino, Fermion Research**

Neutrino-2 is served by the external `fermion` engine. On each Mac that serves it:

```sh
uv tool install fermion-research
```

Tested with version 0.3.29. Without `fermion`, the load is refused (`neutrino_engine_missing`).
`ODYSSAI_ONE_FERMION` gives an explicit path to the launcher, or `off` to disable it. Expected folder:

```text
neutrino-2/                              (or publisher/neutrino-2/)
  config.json                            "model_type": "neutrino2"
  neutrino-2-mac.weights
  drafter/                               optional
    neutrino-2-draft-mac-v4.weights      (or neutrino-2-draft-mac.weights)
    config.json
```

Without the draft, `fermion` runs without speculative decoding. Neither the engine nor the weights ship with
Odyssai-one. They are under the Fermion Community License 1.1, which requires the credit above; the app shows it
whenever Neutrino-2 is loaded.

## API

Port 8686 by default. The app listens on this Mac only, unless "Publish on the local network" or Replica mode is on.

| Route | Use |
|---|---|
| `POST /v1/chat/completions` | chat, OpenAI format |
| `POST /v1/messages` | chat, Anthropic format |
| `POST /v1/embeddings` | embeddings |
| `POST /v1/systemone`, `POST /v1/evaluate` | decision mode (d1 models also accept `images`, d1-Omni also `audio`) |
| `GET /v1/models`, `GET /v1/status`, `GET /health` | served model and state |

```sh
curl http://localhost:8686/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "FermionResearch/Neutrino-2", "messages": [{"role": "user", "content": "Hello"}]}'
```

### Decisions on text, images and audio

A decision model does not write text. It answers closed questions about what you send, with a probability for each
answer: `noul` (yes or no), `choice` (one option among several) and `score` (a level). Questions go in `questions`; the
thing to judge goes in one or more of these fields:

| Field | Content | Read by |
|---|---|---|
| `state` | text or JSON | every decision model |
| `images` | list of images, such as PNG or JPEG | `LiquidAI/d1-2B-MLX-fp16`, `LiquidAI/d1-Omni-2B-MLX-fp16` |
| `audio` | list of WAV, MP3 or FLAC clips | `LiquidAI/d1-Omni-2B-MLX-fp16` |

Each image or clip is a base64 data URL (`data:audio/wav;base64,...`) or an object with `content_type` and `base64`. The
server never downloads a URL. Images and audio can go in the same request, and `state` can be empty. A request body can
be up to 32 MiB.

An image:

```sh
curl http://localhost:8686/v1/systemone -H 'Content-Type: application/json' \
  -d '{"state": "", "questions": {"login": {"type": "noul", "instructions": "Is this a login page?"}}, "images": [{"content_type": "image/png", "base64": "iVBORw0KGgo..."}]}'
```

A recording:

```sh
curl http://localhost:8686/v1/systemone -H 'Content-Type: application/json' \
  -d '{"state": "", "questions": {"refund": {"type": "noul", "instructions": "Is the speaker asking for a refund?"}, "lang": {"type": "choice", "instructions": "Which language is spoken?", "criteria": {"en": "English", "fr": "French"}}}, "audio": [{"content_type": "audio/wav", "base64": "UklGR..."}]}'
```

- **Audio formats**: M4A and Ogg Opus are refused. Convert them first, for example with `ffmpeg -i memo.m4a memo.wav`.
- **Video**: there is no video field. Extract frames from the clip and send them in `images`. To find what changed, send a
  reference image first, then the frame, and ask what the second image adds.
- **Which model reads what**: `GET /v1/models` shows `vision` and `audio` for the loaded model. A model that does not read
  images or audio refuses them with a 422 error.

An API key, when set, protects the `/v1/*` routes. The `/admin/*` routes (load, unload, settings) only answer from
the Mac itself.

## Source tree

| Path | Content |
|---|---|
| `engine/vendor/` | engine core: mlx-lm runner, think tags, model adaptations, decision server. Taken from OdyssAI-X on 2026-11-30, now maintained here |
| `engine/one/` | Odyssai-one's own code: runner supervisor, HTTP server, replica mode, bridges to Splash and fermion |
| `engine/tests/` | pytest tests; none of them loads a model |
| `app/` | Swift menu bar app |
| `scripts/` | app build, dmg, licenses |

## Checks

```sh
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
swift test --package-path app
```

## Build

```sh
scripts/build_app.sh      # dist/Odyssai-one.app
scripts/package_dmg.sh    # signed and notarized dmg
```

The version is in `VERSION`; the build number goes up with each build.

## License

AGPL v3: see `LICENSE` and `NOTICE`. External engines and models keep their own licenses.
