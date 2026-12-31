"""Images on decision routes and the d1-2B (`system_one`) backend of `decision_serve.py`.

No mlx, mlx_vlm or Pillow is installed: the tests drive fake models and replace `open_images`
with a fake that returns sentinel image objects. The HTTP handler and the worker queue are real.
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

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16
PNG_B64 = base64.b64encode(PNG).decode()
DATA_URL = f"data:image/png;base64,{PNG_B64}"
DICT_IMAGE = {"content_type": "image/png", "base64": PNG_B64}
FAKE_DECISION = Path(__file__).resolve().parent / "fake_decision_serve.py"
REAL_OPEN_IMAGES = ds.open_images
NOUL = {"type": "noul", "instructions": "Is this a login page?"}
BOOLEAN = {
    "type": "boolean",
    "instructions": "Is this a boolean check?",
    "criteria": {"true": "yes", "false": "no"},
}
CHOICE = {"type": "choice", "instructions": "Pick one", "criteria": {"a": "option A", "b": "option B"}}
SCORE = {"type": "score", "instructions": "Rate it", "criteria": ["bad", "medium", "good"]}
NATIVE = {"type": "number", "instructions": "How many items?"}
MULTIPLE = {
    "type": "choice",
    "multiple": True,
    "instructions": "Pick several",
    "criteria": {"a": "option A", "c": "option C"},
}


class FakeImage:
    """Stands in for a PIL image opened by `open_images`."""

    def __init__(self, blob: bytes):
        self.blob = blob


@pytest.fixture(autouse=True)
def fake_open_images(monkeypatch):
    """Pillow is absent on the test host: replace only the byte-to-image opening step."""
    monkeypatch.setattr(ds, "open_images", lambda blobs: [FakeImage(b) for b in blobs] if blobs else None)


class FakeSystemOneModel:
    """Fake `mlx_vlm.models.d1_lfm3_vl` model: records calls and answers by question name."""

    def __init__(self, answers=None, usage: int = 42, error: Exception | None = None):
        self.answers = answers or {}
        self.usage = usage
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
            if name in self.answers:
                answers[name] = self.answers[name]
                continue
            t = q.get("type")
            instr = str(q.get("instructions") or "")
            if t == "noul" and "boolean" in instr:
                answers[name] = {"type": "noul", "noul": 0.7}
            elif t == "noul":
                answers[name] = {"type": "noul", "noul": 0.3}
            elif t == "choice" and q.get("multiple"):
                answers[name] = {
                    "type": "choice",
                    "choices": ["a", "c"],
                    "probabilities": {"a": 0.9, "c": 0.7},
                }
            elif t == "choice":
                answers[name] = {
                    "type": "choice",
                    "choice": "b",
                    "confidence": 0.8,
                    "probabilities": {"a": 0.2, "b": 0.8},
                }
            elif t == "score":
                answers[name] = {
                    "type": "score",
                    "score": 2,
                    "confidence": 0.7,
                    "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                }
            else:
                answers[name] = {"type": t, "native": True, "question": q}
        return {"answers": answers, "usage": {"input_tokens": self.usage, "output_tokens": 0}}


class FakeProbabilitiesModel:
    """Fake `mlx_vlm.models.d1` model (old family, `probabilities`)."""

    def __init__(self):
        self.calls: list[dict] = []

    def probabilities(self, processor, state, questions, images=None):
        self.calls.append({"processor": processor, "state": state, "questions": questions, "images": images})
        return [[0.8, 0.2] for _ in questions], 17


class FakeTextBackend:
    """A backend that does not read images."""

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
        srv = ThreadingHTTPServer(("127.0.0.1", 0), ds.make_handler(worker, "d1-2b", cfg))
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


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


# --- detection and probe --------------------------------------------------------------------


def d1_2b_folder(tmp_path: Path, with_vision: bool = True, name: str = "d1-2b") -> str:
    folder = tmp_path / name
    folder.mkdir(parents=True, exist_ok=True)
    cfg = {"architectures": ["D1Model"], "model_type": "lfm3_vl"}
    if with_vision:
        cfg["vision_config"] = {"hidden_size": 1024}
    (folder / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return str(folder)


def test_detect_d1_2b_without_decision_config(tmp_path):
    folder = d1_2b_folder(tmp_path)
    assert not (Path(folder) / "decision_config.json").exists()
    found = ds.detect_format(folder)
    assert found["backend"] == "d1"
    assert (found["prompt_version"], found["readout"]) == ("d1-v1", "d1-answer-slot")
    assert (found["prompt_version"], found["readout"]) in ds.DECLARED_FORMATS
    assert ds.DECLARED_FORMATS[(found["prompt_version"], found["readout"])] == "d1"
    assert ds.probe(folder)["install"] == "mlxvlm"


def test_decision_config_keeps_priority_over_d1_architecture(tmp_path):
    folder = d1_2b_folder(tmp_path)
    (Path(folder) / "decision_config.json").write_text(
        json.dumps({"prompt_version": "letter-v1-semif", "readout": "letter-logit"}), encoding="utf-8"
    )
    found = ds.detect_format(folder)
    assert found["backend"] == "letter"
    assert ds.probe(folder)["backend"] == "letter"
    assert ds.probe(folder)["vision"] is False
    # A declared d1 format still gets `vision: true` from the same config.json.
    (Path(folder) / "decision_config.json").write_text(
        json.dumps({"prompt_version": "d1-v1", "readout": "d1-answer-slot"}), encoding="utf-8"
    )
    assert ds.probe(folder)["backend"] == "d1" and ds.probe(folder)["vision"] is True


@pytest.mark.parametrize(
    ("with_vision", "declared", "expected"),
    [
        (True, None, True),
        (False, None, False),
        (True, {"prompt_version": "d1-v1", "readout": "d1-answer-slot"}, True),
        (True, {"prompt_version": "letter-v1-semif", "readout": "letter-logit"}, False),
    ],
)
def test_probe_vision(tmp_path, with_vision, declared, expected):
    folder = d1_2b_folder(tmp_path, with_vision=with_vision)
    if declared is not None:
        (Path(folder) / "decision_config.json").write_text(json.dumps(declared), encoding="utf-8")
    result = ds.probe(folder)
    assert result["ok"] is True
    assert result["vision"] is expected


def test_probe_vision_false_when_vision_config_is_not_an_object(tmp_path):
    folder = tmp_path / "d1-bad-vision"
    folder.mkdir()
    (folder / "config.json").write_text(
        json.dumps({"architectures": ["D1Model"], "vision_config": "yes"}), encoding="utf-8"
    )
    assert ds.probe(str(folder))["vision"] is False


def test_probe_vision_false_on_refused_folder(tmp_path):
    assert ds.probe(str(tmp_path))["vision"] is False


def test_detect_other_folders_keep_their_behaviour(tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"architectures": ["SomeModel"]}), encoding="utf-8")
    with pytest.raises(ValueError, match="not a decision model"):
        ds.detect_format(str(other))
    clm = tmp_path / "clm"
    clm.mkdir()
    (clm / "config.json").write_text(
        json.dumps(
            {"model_type": "clm", "checkpoints": ["head.safetensors"], "encoder_pooling": "last-token"}
        ),
        encoding="utf-8",
    )
    assert ds.detect_format(str(clm))["backend"] == "clm"


# --- image decoding ------------------------------------------------------------------------


def test_decode_images_accepts_both_shapes_and_returns_exact_bytes():
    assert ds.decode_images([DATA_URL, DICT_IMAGE]) == [PNG, PNG]


@pytest.mark.parametrize("raw", [None, []])
def test_decode_images_no_image(raw):
    assert ds.decode_images(raw) is None


@pytest.mark.parametrize(
    "raw",
    [
        "not a list",
        {"content_type": "image/png", "base64": PNG_B64},
        3,
        [123],
        ["https://example.com/a.png"],
        ["http://example.com/a.png"],
        ["plain text"],
        ["data:text/plain;base64," + PNG_B64],
        ["data:image/png,not-base64"],
        ["data:image/png;base64,***not-base64***"],
        [{}],
        [{"content_type": "image/png"}],
        [{"base64": 42}],
        [{"content_type": "text/plain", "base64": PNG_B64}],
        [{"content_type": "image/png", "base64": "***"}],
        [{"base64": ""}],
    ],
)
def test_decode_images_refuses_bad_shapes_and_bad_base64(raw):
    with pytest.raises(ValueError, match="images"):
        ds.decode_images(raw)


def test_open_images_unreadable_image_is_value_error(monkeypatch):
    """The real `open_images` imports Pillow inside and maps a decode failure to ValueError."""
    pil_image = types.ModuleType("PIL.Image")
    pil_image.open = lambda _stream: (_ for _ in ()).throw(OSError("cannot identify image file"))
    pil = types.ModuleType("PIL")
    pil.Image = pil_image
    monkeypatch.setitem(sys.modules, "PIL", pil)
    monkeypatch.setitem(sys.modules, "PIL.Image", pil_image)
    with pytest.raises(ValueError, match="images\\[0\\]: unreadable image"):
        REAL_OPEN_IMAGES([b"not an image"])


def test_body_caps_are_32_mib():
    assert ds.MAX_BODY == 32 * 1024 * 1024
    assert one_server.DECISION_BODY_MAX == 32 * 1024 * 1024


# --- `_load_d1` selects the family ---------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "expected"),
    [
        (FakeProbabilitiesModel(), ds.D1Backend),
        (FakeSystemOneModel(), ds.D1SystemOneBackend),
    ],
)
def test_load_d1_selects_backend_from_model_capabilities(monkeypatch, model, expected):
    fake_vlm = types.ModuleType("mlx_vlm")
    fake_vlm.load = lambda _dir: (model, "processor")
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)
    backend = ds._load_d1("fake-dir", {"backend": "d1"})
    assert isinstance(backend, expected)


def test_load_d1_still_refuses_a_model_without_readout(monkeypatch):
    fake_vlm = types.ModuleType("mlx_vlm")
    fake_vlm.load = lambda _dir: (object(), "processor")
    monkeypatch.setitem(sys.modules, "mlx_vlm", fake_vlm)
    with pytest.raises(RuntimeError, match="did not load as a d1 decision model"):
        ds._load_d1("fake-dir", {"backend": "d1"})


# --- both d1 families receive the images ----------------------------------------------------


def test_old_d1_family_passes_images_to_probabilities():
    model = FakeProbabilitiesModel()
    backend = ds.D1Backend(model, "processor", decision_core)
    worker = start_worker(backend, model.calls)
    res = worker.submit("some state", {"q": NOUL}, [PNG, PNG])
    assert res == {
        "q": ({"type": "noul", "noul": 0.8, "probability": 0.8, "value": True, "confidence": 0.8}, 17)
    }
    call = model.calls[-1]
    assert call["processor"] == "processor"
    assert call["state"] == "some state"
    assert call["questions"] == [{"type": "noul", "instructions": NOUL["instructions"], "criteria": None}]
    assert [img.blob for img in call["images"]] == [PNG, PNG]


def test_new_d1_family_receives_images_as_media(decision_http):
    model = FakeSystemOneModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(
        base,
        "/v1/systemone",
        {
            "state": "Describe the screenshot",
            "questions": {"q": NOUL},
            "images": [DATA_URL, DICT_IMAGE],
        },
    )
    assert status == 200
    assert body["answers"]["q"]["value"] is False
    assert body["usage"] == {"input_tokens": 42, "output_tokens": 0}
    call = model.calls[-1]
    assert call["state"] == "Describe the screenshot"
    assert [img.blob for img in call["media"]] == [PNG, PNG]


def test_images_travel_through_submit_queue_and_decide_all():
    model = FakeSystemOneModel()
    backend = ds.D1SystemOneBackend(model, decision_core)
    worker = start_worker(backend, model.calls)
    res = worker.submit("state", {"q": NOUL}, [PNG])
    assert res["q"][0]["type"] == "noul"
    assert [img.blob for img in model.calls[-1]["media"]] == [PNG]


# --- new backend answer contract -----------------------------------------------------------


def test_system_one_formats_noul_boolean_choice_score_and_passes_native_types():
    model = FakeSystemOneModel()
    backend = ds.D1SystemOneBackend(model, decision_core)
    worker = start_worker(backend, model.calls)
    questions = {"n": NOUL, "b": BOOLEAN, "c": CHOICE, "s": SCORE, "num": NATIVE, "multi": MULTIPLE}
    res = worker.submit("state", questions, [PNG])
    call = model.calls[-1]
    assert call["questions"]["n"] == {"type": "noul", "instructions": NOUL["instructions"], "criteria": None}
    assert call["questions"]["b"] == {
        "type": "noul",
        "instructions": BOOLEAN["instructions"],
        "criteria": {"true": "yes", "false": "no"},
    }
    assert call["questions"]["c"] == {
        "type": "choice",
        "instructions": CHOICE["instructions"],
        "criteria": {"a": "option A", "b": "option B"},
    }
    assert call["questions"]["s"] == {
        "type": "score",
        "instructions": SCORE["instructions"],
        "criteria": ["bad", "medium", "good"],
    }
    assert call["questions"]["num"] == NATIVE
    assert call["questions"]["multi"] == MULTIPLE

    assert res["n"][0] == {"type": "noul", "noul": 0.3, "probability": 0.3, "value": False, "confidence": 0.7}
    assert res["b"][0] == {
        "type": "boolean",
        "noul": 0.7,
        "probability": 0.7,
        "value": True,
        "confidence": 0.7,
    }
    assert res["c"][0] == {
        "type": "choice",
        "choice": "b",
        "probabilities": {"a": 0.2, "b": 0.8},
        "confidence": 0.8,
    }
    assert res["s"][0] == {
        "type": "score",
        "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
        "score": 2,
        "expected": pytest.approx(1.6),
        "confidence": 0.7,
        "legend": {"0": "bad", "1": "medium", "2": "good"},
    }
    assert res["num"][0] == {"type": "number", "native": True, "question": NATIVE}
    assert res["multi"][0] == {"type": "choice", "choices": ["a", "c"], "probabilities": {"a": 0.9, "c": 0.7}}
    # Total tokens on the first question only.
    assert [n for _a, n in res.values()] == [42, 0, 0, 0, 0, 0]


def test_system_one_empty_state_with_image_passes_none():
    model = FakeSystemOneModel()
    backend = ds.D1SystemOneBackend(model, decision_core)
    worker = start_worker(backend, model.calls)
    worker.submit("", {"q": NOUL}, [PNG])
    assert model.calls[-1]["state"] is None
    worker.submit(None, {"q": NOUL}, [PNG])
    assert model.calls[-1]["state"] is None
    worker.submit("described state", {"q": NOUL}, [PNG])
    assert model.calls[-1]["state"] == "described state"
    worker.submit("", {"q": NOUL})
    assert model.calls[-1]["state"] == ""


@pytest.mark.parametrize("questions", [{}, [], {"q": "not an object"}])
def test_system_one_invalid_questions_is_value_error(questions):
    backend = ds.D1SystemOneBackend(FakeSystemOneModel(), decision_core)
    with pytest.raises(ValueError):
        backend.answer_all("state", questions)


def test_system_one_value_error_from_model_is_422(decision_http):
    model = FakeSystemOneModel(error=ValueError("invalid question"))
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, "/v1/evaluate", {"questions": {"q": NOUL}})
    assert status == 422
    assert body == {"error": "invalid question"}


# --- refusals on the wire -----------------------------------------------------------------


@pytest.mark.parametrize(
    "images",
    [
        "not a list",
        7,
        [123],
        ["https://example.com/a.png"],
        ["data:text/plain;base64," + PNG_B64],
        ["data:image/png;base64,***"],
        [{"content_type": "image/png"}],
        [{"content_type": "image/png", "base64": "***"}],
    ],
)
def test_bad_images_are_refused_with_422_and_a_clear_message(decision_http, images):
    model = FakeSystemOneModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, "/v1/systemone", {"questions": {"q": NOUL}, "images": images})
    assert status == 422
    assert body["error"]
    assert model.calls == []


def test_unreadable_image_bytes_are_422(decision_http, monkeypatch):
    monkeypatch.setattr(
        ds,
        "open_images",
        lambda _blobs: (_ for _ in ()).throw(
            ValueError("images[0]: unreadable image: cannot identify image file")
        ),
    )
    model = FakeSystemOneModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, "/v1/systemone", {"questions": {"q": NOUL}, "images": [DICT_IMAGE]})
    assert status == 422
    assert "unreadable image" in body["error"]
    assert model.calls == []


@pytest.mark.parametrize("path", ["/v1/systemone", "/v1/evaluate"])
def test_text_backend_refuses_an_image_with_422(decision_http, path):
    backend = FakeTextBackend()
    base, worker = decision_http(backend, calls=backend.calls, cfg={"backend": "letter"})
    status, body = http_json(base, path, {"questions": {"q": NOUL}, "images": [DATA_URL]})
    assert status == 422
    assert body == {"error": "this decision model does not read images"}
    assert backend.calls == []
    with pytest.raises(ValueError, match="this decision model does not read images"):
        worker.submit("state", {"q": NOUL}, [PNG])


@pytest.mark.parametrize("questions", [{}, [], {"q": "not an object"}])
def test_invalid_questions_on_http_are_422(decision_http, questions):
    model = FakeSystemOneModel()
    base, _ = decision_http(model, calls=model.calls)
    status, body = http_json(base, "/v1/systemone", {"questions": questions, "images": [DATA_URL]})
    assert status == 422
    assert "question" in body["error"]


@pytest.mark.parametrize("images", [None, []])
def test_absent_null_or_empty_images_mean_no_image(decision_http, images):
    model = FakeSystemOneModel()
    base, _ = decision_http(model, calls=model.calls)
    payload = {"state": "text state", "questions": {"q": NOUL}}
    if images is not None:
        payload["images"] = images
    status, body = http_json(base, "/v1/systemone", payload)
    assert status == 200
    assert body["answers"]["q"]["noul"] == 0.3
    assert model.calls[-1]["state"] == "text state"
    assert model.calls[-1]["media"] is None


def test_http_handler_serves_both_routes_with_both_image_shapes(decision_http):
    model = FakeSystemOneModel()
    base, _ = decision_http(model, calls=model.calls)
    for path in ("/v1/systemone", "/v1/evaluate"):
        status, body = http_json(
            base,
            path,
            {
                "state": "",
                "questions": {"q": CHOICE},
                "images": [DATA_URL, DICT_IMAGE],
            },
        )
        assert status == 200
        assert body["answers"]["q"] == {
            "type": "choice",
            "choice": "b",
            "probabilities": {"a": 0.2, "b": 0.8},
            "confidence": 0.8,
        }
        assert body["usage"] == {"input_tokens": 42, "output_tokens": 0}
        assert model.calls[-1]["state"] is None
        assert [img.blob for img in model.calls[-1]["media"]] == [PNG, PNG]


# --- `vision` in `/v1/models` and `/admin/state` --------------------------------------------


@pytest.mark.parametrize("probe_vision", [True, False, None])
def test_engine_reports_vision_for_decision_model(serve, tmp_path, probe_vision):
    folder = tmp_path / "d1-2b"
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
    if probe_vision is not None:
        probe["vision"] = probe_vision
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
        expected = probe_vision is True
        models = json.loads(http_request(base, "GET", "/v1/models"))
        assert models["data"][0]["kind"] == "decision"
        assert models["data"][0]["vision"] is expected
        state = json.loads(http_request(base, "GET", "/admin/state"))
        assert state["vision"] is expected
    finally:
        engine.shutdown()


def http_request(base: str, method: str, path: str) -> bytes:
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=5)
    try:
        conn.request(method, path)
        return conn.getresponse().read()
    finally:
        conn.close()


@pytest.mark.parametrize("kind", ["choice", "score", "noul"])
def test_option_without_description_is_never_the_word_none(kind):
    """A null description (`{"open": null}`, LiteLLM's own form) falls back to the label."""
    labels = {"choice": ["open", "closed"], "score": ["0", "1"], "noul": ["true", "false"]}[kind]
    opts = decision_core.options_of({"type": kind, "criteria": dict.fromkeys(labels)})
    expected = ["yes", "no"] if kind == "noul" else labels
    assert opts == list(zip(expected, expected, strict=True))
