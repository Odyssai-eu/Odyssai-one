"""Audio on decision routes (`/v1/systemone`, `/v1/evaluate`) and d1-Omni's `media` path.

No model, miniaudio, numpy or Pillow is installed: the tests drive fake models and replace the
decoding libraries with fakes. The HTTP handler, worker queue, Odyssai-one server and relay are
real.
"""

import base64
import http.client
import json
import socket
import sys
import threading
import types
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one import server as one_server
from one.app import Engine
from one.config import Config
from one.decision import DecisionServer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "vendor" / "decision"))
import decision_core  # noqa: E402
import decision_serve as ds  # noqa: E402

WAV = b"RIFF0000WAVEfmt "
MP3 = b"ID3\x03\x00\x00\x00"
FLAC = b"fLaC\x00\x00\x00\x22"
WAV_B64 = base64.b64encode(WAV).decode()
MP3_B64 = base64.b64encode(MP3).decode()
FLAC_B64 = base64.b64encode(FLAC).decode()
AUDIO_DATA_URL = f"data:audio/wav;base64,{WAV_B64}"
AUDIO_MP3_URL = f"data:audio/mpeg;base64,{MP3_B64}"
DICT_AUDIO = {"content_type": "audio/wav", "base64": WAV_B64}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
PNG_B64 = base64.b64encode(PNG).decode()
IMAGE_DATA_URL = f"data:image/png;base64,{PNG_B64}"
DICT_IMAGE = {"content_type": "image/png", "base64": PNG_B64}
SAMPLES = [0.1, -0.2, 0.3]
FAKE_DECISION = Path(__file__).resolve().parent / "fake_decision_serve.py"
REAL_OPEN_AUDIO = ds.open_audio
NOUL = {"type": "noul", "instructions": "Is this a login page?"}
CHOICE = {"type": "choice", "instructions": "Pick one", "criteria": {"a": "option A", "b": "option B"}}


class FakeImage:
    """Stands in for a PIL image opened by `open_images`."""

    def __init__(self, blob: bytes):
        self.blob = blob

    def __eq__(self, other):
        return isinstance(other, FakeImage) and self.blob == other.blob


class FakeArray(list):
    """Stands in for a numpy float32 array created from `decoded.samples`."""

    def __init__(self, samples, dtype=None):
        super().__init__(samples)
        self.dtype = dtype

    @property
    def size(self) -> int:
        return len(self)


@pytest.fixture(autouse=True)
def fake_media_libs(monkeypatch):
    """miniaudio, numpy and Pillow are absent on the test host: replace only the decoding step."""
    mini = types.ModuleType("miniaudio")
    mini.SampleFormat = types.SimpleNamespace(FLOAT32="FLOAT32")
    mini.Error = type("Error", (Exception,), {})

    def decode(blob, output_format=None, nchannels=None, sample_rate=None):
        assert (output_format, nchannels, sample_rate) == (mini.SampleFormat.FLOAT32, 1, 16000)
        if blob not in (WAV, MP3, FLAC):
            raise mini.Error("cannot decode audio")
        return types.SimpleNamespace(samples=list(SAMPLES))

    mini.decode = decode
    np = types.ModuleType("numpy")
    np.float32 = "float32"
    np.array = lambda samples, dtype=None: FakeArray(samples, dtype)
    monkeypatch.setitem(sys.modules, "miniaudio", mini)
    monkeypatch.setitem(sys.modules, "numpy", np)
    monkeypatch.setattr(ds, "open_images", lambda blobs: [FakeImage(b) for b in blobs] if blobs else None)


class FakeSystemOneModel:
    """Fake `mlx_vlm.models.d1_lfm3_vl`: d1-2B's `decision_media`, no audio."""

    decision_media = ("images",)

    def __init__(self, error: Exception | None = None):
        self.error = error
        self.calls: list[dict] = []

    def system_one(self, state, questions, media=None, score_readout="median"):
        self.calls.append(
            {"state": state, "questions": questions, "media": media, "score_readout": score_readout}
        )
        if self.error is not None and "warm-up" not in str(questions):
            raise self.error
        answers = {}
        for name, q in questions.items():
            if q.get("type") == "choice":
                answers[name] = {
                    "type": "choice",
                    "choice": "b",
                    "confidence": 0.8,
                    "probabilities": {"a": 0.2, "b": 0.8},
                }
            else:
                answers[name] = {"type": "noul", "noul": 0.3}
        return {"answers": answers, "usage": {"input_tokens": 42, "output_tokens": 0}}


class FakeOmniModel(FakeSystemOneModel):
    """Fake `d1-Omni`: declares images and audio in `decision_media`."""

    decision_media = ("images", "audio")


class FakeTextBackend:
    """A backend that reads neither images nor audio."""

    device = "cpu"

    def __init__(self):
        self.dc = decision_core
        self.calls: list[tuple] = []

    def dist_items(self, state, items):
        self.calls.append((state, items))
        return [({"yes": 0.9, "no": 0.1}, 5, {}) for _ in items]


def start_worker(backend, calls=None, cfg=None):
    cfg = cfg or {"backend": "d1"}
    backend.device = "cpu"  # the worker clears the MLX cache after each job; mlx is absent here
    worker = ds.Worker("fake-model", False, factory=lambda: backend, cfg=cfg)
    worker.start()
    assert worker.ready.wait(5), worker.error
    assert worker.error is None
    if calls is not None:
        calls.clear()  # drop the warm-up call
    return worker


@pytest.fixture
def decision_http():
    """Real ThreadingHTTPServer on `make_handler`, stopped at the end of the test."""
    started = []

    def start(backend, calls=None, cfg=None):
        if isinstance(backend, FakeSystemOneModel):
            backend = ds.D1SystemOneBackend(backend, decision_core)
        worker = start_worker(backend, calls, cfg)
        cfg = cfg or {"backend": "d1"}
        srv = ThreadingHTTPServer(("127.0.0.1", 0), ds.make_handler(worker, "d1-omni", cfg))
        thread = threading.Thread(target=srv.serve_forever, daemon=True)
        thread.start()
        started.append((srv, thread))
        return f"http://127.0.0.1:{srv.server_address[1]}", worker

    yield start
    for srv, thread in started:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=5)


def http_json(base: str, path: str, payload: dict) -> tuple[int, dict]:
    raw = json.dumps(payload).encode()
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5)
    try:
        conn.request("POST", path, body=raw, headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        return resp.status, json.loads(resp.read())
    finally:
        conn.close()


def http_request(base: str, method: str, path: str, payload=None) -> dict:
    parts = urlsplit(base)
    body = None if payload is None else json.dumps(payload).encode()
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5)
    try:
        conn.request(method, path, body=body, headers={"Content-Type": "application/json"} if body else {})
        return json.loads(conn.getresponse().read())
    finally:
        conn.close()


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def clip() -> dict:
    return {"type": "audio", "audio": FakeArray(SAMPLES, "float32"), "sampling_rate": 16000}


# --- probe ------------------------------------------------------------------------------------


def d1_folder(tmp_path: Path, name: str, model_type: str, audio: bool = False, vision: bool = True) -> str:
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"architectures": ["D1Model"], "model_type": model_type}
    if vision:
        cfg["vision_config"] = {"hidden_size": 1024}
    if audio:
        cfg["audio_encoder_config"] = {"hidden_size": 1024}
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return str(folder)


def test_probe_d1_omni(tmp_path):
    folder = d1_folder(tmp_path, "d1-omni", "lfm3_omni", audio=True)
    result = ds.probe(folder)
    assert result["ok"] is True
    assert result["backend"] == "d1"
    assert result["vision"] is True
    assert result["audio"] is True
    assert result["install"] == "mlxvlm"


def test_probe_d1_2b_has_no_audio(tmp_path):
    folder = d1_folder(tmp_path, "d1-2b", "lfm3_vl", audio=False)
    result = ds.probe(folder)
    assert result["ok"] is True
    assert result["backend"] == "d1"
    assert result["vision"] is True
    assert result["audio"] is False


@pytest.mark.parametrize(
    ("model_type", "audio_config"),
    [("lfm3_omni", None), ("lfm3_omni", "yes"), ("lfm3_vl", {"hidden_size": 1024})],
)
def test_probe_audio_requires_lfm3_omni_and_object_audio_encoder_config(tmp_path, model_type, audio_config):
    folder = d1_folder(tmp_path, "d1-omni-bad", model_type, audio=False)
    if audio_config is not None:
        cfg = json.loads((Path(folder) / "config.json").read_text(encoding="utf-8"))
        cfg["audio_encoder_config"] = audio_config
        (Path(folder) / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    assert ds.probe(folder)["audio"] is False


def test_probe_text_and_refused_folders_carry_audio_false(tmp_path):
    letter = tmp_path / "letter"
    letter.mkdir()
    (letter / "decision_config.json").write_text(
        json.dumps({"prompt_version": "letter-v1-semif", "readout": "letter-logit"}), encoding="utf-8"
    )
    assert ds.probe(str(letter))["audio"] is False
    text = tmp_path / "text-model"
    text.mkdir()
    (text / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    result = ds.probe(str(text))
    assert result["ok"] is False
    assert result["audio"] is False
    assert result["vision"] is False
    assert "not a decision model" in result["error"]


# --- base64 decoding --------------------------------------------------------------------------


def test_decode_audio_accepts_both_shapes_and_all_read_formats():
    assert ds.decode_audio([AUDIO_DATA_URL, DICT_AUDIO]) == [WAV, WAV]
    assert ds.decode_audio([AUDIO_MP3_URL, f"data:audio/flac;base64,{FLAC_B64}"]) == [MP3, FLAC]
    assert ds.decode_audio([{"content_type": "audio/mpeg", "base64": MP3_B64}]) == [MP3]


@pytest.mark.parametrize("raw", [None, []])
def test_decode_audio_no_audio(raw):
    assert ds.decode_audio(raw) is None


@pytest.mark.parametrize(
    "raw",
    [
        "not a list",
        {"content_type": "audio/wav", "base64": WAV_B64},
        3,
        [123],
        ["http://example.com/a.wav"],
        ["https://example.com/a.wav"],
        ["plain text"],
        ["data:image/png;base64," + WAV_B64],
        ["data:audio/wav,not-base64"],
        ["data:audio/wav;base64,***not-base64***"],
        [{}],
        [{"content_type": "audio/wav"}],
        [{"base64": 42}],
        [{"content_type": "image/png", "base64": WAV_B64}],
        [{"content_type": "audio/wav", "base64": "***"}],
        [{"base64": ""}],
    ],
)
def test_decode_audio_refuses_bad_shapes_and_bad_base64(raw):
    with pytest.raises(ValueError, match="audio"):
        ds.decode_audio(raw)


def test_decode_images_messages_are_unchanged():
    assert ds.decode_images([IMAGE_DATA_URL, DICT_IMAGE]) == [PNG, PNG]
    with pytest.raises(ValueError, match=r"^'images' must be a list of base64 images$"):
        ds.decode_images("not a list")
    with pytest.raises(
        ValueError,
        match=r"^images\[0\]: http\(s\) URLs are not downloaded; "
        r"send base64 image data$",
    ):
        ds.decode_images(["https://example.com/a.png"])
    with pytest.raises(ValueError, match=r"^images\[0\]: expected a data:image/\.\.\.;base64,\.\.\. URL$"):
        ds.decode_images(["data:text/plain;base64," + PNG_B64])
    with pytest.raises(ValueError, match=r"^images\[0\]: empty image$"):
        ds.decode_images(["data:image/png;base64,"])


def test_open_audio_builds_float32_waveforms_with_miniaudio_options():
    clips = REAL_OPEN_AUDIO([WAV, MP3, FLAC])
    assert len(clips) == 3
    for wave in clips:
        assert isinstance(wave, FakeArray)
        assert wave.dtype == "float32"
        assert wave == SAMPLES


def test_open_audio_unreadable_or_empty_clip_names_the_element_and_formats(monkeypatch):
    with pytest.raises(ValueError, match=r"audio\[0\].*WAV, MP3 or FLAC"):
        REAL_OPEN_AUDIO([b"not audio"])
    with pytest.raises(ValueError, match=r"audio\[1\].*WAV, MP3 or FLAC"):
        REAL_OPEN_AUDIO([WAV, b"not audio"])

    empty = types.ModuleType("miniaudio")
    empty.SampleFormat = types.SimpleNamespace(FLOAT32="FLOAT32")
    empty.decode = lambda *_a, **_kw: types.SimpleNamespace(samples=[])
    monkeypatch.setitem(sys.modules, "miniaudio", empty)
    with pytest.raises(ValueError, match=r"audio\[0\].*WAV, MP3 or FLAC"):
        REAL_OPEN_AUDIO([WAV])


# --- `media` on the worker and the HTTP handler ----------------------------------------------


def test_audio_travels_through_submit_queue_and_decide_all():
    model = FakeOmniModel()
    backend = ds.D1SystemOneBackend(model, decision_core)
    worker = start_worker(backend, model.calls)
    res = worker.submit("some state", {"q": NOUL}, None, [WAV])
    assert res["q"][0]["noul"] == 0.3
    call = model.calls[-1]
    assert call["state"] == "some state"
    assert call["media"] == [clip()]


def test_media_holds_images_then_clips_in_order(decision_http):
    model = FakeOmniModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(
        base,
        "/v1/systemone",
        {
            "state": "Describe both",
            "questions": {"q": CHOICE},
            "images": [IMAGE_DATA_URL, DICT_IMAGE],
            "audio": [AUDIO_DATA_URL, {"content_type": "audio/mpeg", "base64": MP3_B64}],
        },
    )
    assert status == 200
    assert body["answers"]["q"]["choice"] == "b"
    assert body["usage"] == {"input_tokens": 42, "output_tokens": 0}
    call = model.calls[-1]
    assert call["state"] == "Describe both"
    assert len(call["media"]) == 4
    assert [img.blob for img in call["media"][:2]] == [PNG, PNG]
    assert call["media"][2:] == [clip(), clip()]


@pytest.mark.parametrize("state", ["", None])
def test_audio_alone_with_empty_state_passes_none(decision_http, state):
    model = FakeOmniModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(
        base, "/v1/systemone", {"state": state, "questions": {"q": NOUL}, "audio": [AUDIO_DATA_URL]}
    )
    assert status == 200
    assert model.calls[-1]["state"] is None
    assert model.calls[-1]["media"] == [clip()]


@pytest.mark.parametrize("audio", [None, []])
def test_absent_null_or_empty_audio_mean_no_audio(decision_http, audio):
    model = FakeOmniModel()
    base, _ = decision_http(model, calls=model.calls)
    payload = {"state": "text state", "questions": {"q": NOUL}}
    if audio is not None:
        payload["audio"] = audio
    status, body = http_json(base, "/v1/systemone", payload)
    assert status == 200
    assert body["answers"]["q"]["noul"] == 0.3
    assert model.calls[-1]["state"] == "text state"
    assert model.calls[-1]["media"] is None


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_both_routes_accept_audio(decision_http, path):
    model = FakeOmniModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, path, {"questions": {"q": NOUL}, "audio": [DICT_AUDIO]})
    assert status == 200
    assert body["answers"]["q"] == {
        "type": "noul",
        "noul": 0.3,
        "probability": 0.3,
        "value": False,
        "confidence": 0.7,
    }
    assert model.calls[-1]["media"] == [clip()]


def test_image_only_request_gives_the_exact_same_model_call_as_before(decision_http):
    model = FakeSystemOneModel()  # d1-2B: decision_media = ("images",)
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(
        base,
        "/v1/systemone",
        {
            "state": "Describe the screenshot",
            "questions": {"q": NOUL},
            "images": [IMAGE_DATA_URL, DICT_IMAGE],
        },
    )
    assert status == 200
    assert body["answers"]["q"]["noul"] == 0.3
    assert model.calls[-1] == {
        "state": "Describe the screenshot",
        "questions": {"q": {"type": "noul", "instructions": NOUL["instructions"], "criteria": None}},
        "media": [FakeImage(PNG), FakeImage(PNG)],
        "score_readout": "median",
    }


# --- refusals on the wire --------------------------------------------------------------------


@pytest.mark.parametrize(
    "audio",
    [
        "not a list",
        7,
        [123],
        ["https://example.com/a.wav"],
        ["data:image/png;base64," + WAV_B64],
        ["data:audio/wav;base64,***"],
        [{"content_type": "audio/wav"}],
        [{"content_type": "audio/wav", "base64": "***"}],
        [{"content_type": "image/png", "base64": WAV_B64}],
    ],
)
def test_bad_audio_is_refused_with_422_and_a_clear_message(decision_http, audio):
    model = FakeOmniModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, "/v1/systemone", {"questions": {"q": NOUL}, "audio": audio})
    assert status == 422
    assert "audio" in body["error"]
    assert model.calls == []


def test_unreadable_audio_bytes_are_422_and_name_the_element(decision_http):
    model = FakeOmniModel()
    base, _ = decision_http(model, calls=model.calls)
    bad = {"content_type": "audio/mp4", "base64": base64.b64encode(b"M4A data").decode()}
    status, body = http_json(base, "/v1/systemone", {"questions": {"q": NOUL}, "audio": [DICT_AUDIO, bad]})
    assert status == 422
    assert "audio[1]" in body["error"]
    assert "WAV, MP3 or FLAC" in body["error"]
    assert model.calls == []


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_d1_2b_refuses_audio_before_decoding_the_waveform(decision_http, monkeypatch, path):
    def explode(_blobs):
        raise AssertionError("waveform decoded despite the refusal")

    monkeypatch.setattr(ds, "open_audio", explode)
    model = FakeSystemOneModel()  # decision_media = ("images",)
    base, worker = decision_http(model, calls=model.calls)
    status, body = http_json(base, path, {"questions": {"q": NOUL}, "audio": [DICT_AUDIO]})
    assert status == 422
    assert body == {"error": "this decision model does not read audio"}
    assert model.calls == []
    with pytest.raises(ValueError, match="this decision model does not read audio"):
        worker.submit("state", {"q": NOUL}, None, [WAV])


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_text_backend_refuses_audio_with_422(decision_http, path):
    backend = FakeTextBackend()
    base, worker = decision_http(backend, calls=backend.calls, cfg={"backend": "letter"})
    status, body = http_json(base, path, {"questions": {"q": NOUL}, "audio": [DICT_AUDIO]})
    assert status == 422
    assert body == {"error": "this decision model does not read audio"}
    assert backend.calls == []
    with pytest.raises(ValueError, match="this decision model does not read audio"):
        worker.submit("state", {"q": NOUL}, None, [WAV])


def test_value_error_from_model_with_audio_is_422(decision_http):
    model = FakeOmniModel(error=ValueError("invalid question"))
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, "/v1/evaluate", {"questions": {"q": NOUL}, "audio": [DICT_AUDIO]})
    assert status == 422
    assert body == {"error": "invalid question"}


# --- `audio` published by the engine ---------------------------------------------------------


@pytest.mark.parametrize("probe_audio", [True, False, None])
def test_engine_reports_audio_for_decision_model_and_clears_it_on_unload(serve, tmp_path, probe_audio):
    folder = tmp_path / "d1-omni"
    folder.mkdir()
    probe = {
        "ok": True,
        "backend": "d1",
        "install": "mlxvlm",
        "prompt_version": "d1-v1",
        "readout": "d1-answer-slot",
        "venv": "/opt/venv",
        "server_version": "fake",
    }
    if probe_audio is not None:
        probe["audio"] = probe_audio
    (folder / "probe.json").write_text(json.dumps(probe), encoding="utf-8")
    engine = Engine(
        Config(mode="decision", port=free_port() - 1, models_dir=tmp_path / "models"),
        decision_probe=lambda path: json.loads((Path(path) / "probe.json").read_text(encoding="utf-8")),
        decision_pythons={"mlx": sys.executable, "mlxvlm": sys.executable},
        decision_factory=lambda python, path, port, name: DecisionServer(
            sys.executable, path, port, name, script=FAKE_DECISION
        ),
        load_timeout_s=5,
    )
    base = serve(engine)
    try:
        status, _ = http_json(base, "/admin/load", {"model": str(folder)})
        assert status == 202
        assert engine.wait_loaded(5)
        expected = probe_audio is True
        models = http_request(base, "GET", "/v1/models")
        assert models["data"][0]["kind"] == "decision"
        assert models["data"][0]["audio"] is expected
        assert http_request(base, "GET", "/admin/state")["audio"] is expected
        assert http_request(base, "GET", "/v1/status")["audio"] is expected
        assert http_request(base, "POST", "/admin/unload") == {"status": "absent"}
        assert engine.audio is False
        assert http_request(base, "GET", "/admin/state")["audio"] is False
        assert http_request(base, "GET", "/v1/models")["data"] == []
    finally:
        engine.shutdown()


def test_non_decision_model_reports_audio_false():
    fake_runner = types.SimpleNamespace(state="ready", queue_depth=0, last_tps=None, error=None, batch=False)
    engine = Engine(Config(), runner=fake_runner, model_id="fake-model")
    assert engine.audio is False
    (entry,) = engine.models()
    assert entry["audio"] is False and entry["vision"] is False
    assert engine.state()["audio"] is False


# --- relay by the Odyssai-one server (server.py needs no change) -------------------------------


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_odyssai_one_server_relays_audio_byte_for_byte(serve, tmp_path, path):
    folder = tmp_path / "d1-omni"
    folder.mkdir()
    (folder / "mode.txt").write_text("ok", encoding="utf-8")
    (folder / "probe.json").write_text(
        json.dumps({"ok": True, "audio": True, "vision": True, "backend": "d1", "install": "mlxvlm"}),
        encoding="utf-8",
    )
    engine = Engine(
        Config(mode="decision", port=free_port() - 1, models_dir=tmp_path / "models"),
        decision_probe=lambda p: json.loads((Path(p) / "probe.json").read_text(encoding="utf-8")),
        decision_pythons={"mlx": sys.executable, "mlxvlm": sys.executable},
        decision_factory=lambda python, p, port, name: DecisionServer(
            sys.executable, p, port, name, script=FAKE_DECISION
        ),
        load_timeout_s=5,
    )
    base = serve(engine)
    try:
        http_json(base, "/admin/load", {"model": str(folder)})
        assert engine.wait_loaded(5)
        payload = {
            "state": "What is said?",
            "questions": {"q": NOUL},
            "audio": [AUDIO_DATA_URL, {"content_type": "audio/mpeg", "base64": MP3_B64}],
            "images": [IMAGE_DATA_URL],
            "echo_raw": True,
        }
        raw = json.dumps(payload).encode()
        status, body = http_json(base, path, payload)
        assert status == 200
        assert body["echo"]["audio"] == payload["audio"]
        assert body["echo"]["images"] == payload["images"]
        assert body["echo_raw"] == raw.decode()
        assert one_server.DECISION_BODY_MAX == 32 * 1024 * 1024
    finally:
        engine.shutdown()
