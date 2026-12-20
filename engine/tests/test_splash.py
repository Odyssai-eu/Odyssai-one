"""Tests du moteur externe Splash : detection, pont JSONL/SSE, chat/Anthropic, et routage Engine."""

from __future__ import annotations

import json
import os
import signal
import stat
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from one import anthropic, chat, reasoning, splash
from one.app import Engine
from one.config import Config
from one.runner_splash import SplashBackend, build_splash_body, http_error_event
from one.supervisor import Runner, splash_runner_command

FAKE_RUNNER = Path(__file__).resolve().parent / "fake_runner.py"


def _make_executable(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _make_model(folder: Path, config: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (folder / "model.safetensors").write_bytes(b"0" * 16)
    return folder


def test_find_launcher_env_override_and_disable(tmp_path):
    exe = _make_executable(tmp_path / "splash")
    assert splash.find_launcher({"ODYSSAI_ONE_SPLASH": str(exe)}) == exe
    assert splash.find_launcher({"ODYSSAI_ONE_SPLASH": "off"}) is None
    assert splash.find_launcher({"ODYSSAI_ONE_SPLASH": "0"}) is None
    assert splash.find_launcher({"ODYSSAI_ONE_SPLASH": str(tmp_path / "absent")}) is None


def test_detect_family_uses_engine_model_check_and_fallback(tmp_path):
    root = tmp_path / "splash-pkg"
    _make_executable(
        root / "engine" / "splash",
        '#!/bin/sh\necho \'{"family":"Qwen3.8-27B"}\'\n',
    )
    launcher = _make_executable(
        tmp_path / "bin" / "splash",
        f'#!/bin/sh\nROOT="{root}"\nexit 0\n',
    )
    model_dir = _make_model(tmp_path / "m", {"model_type": "qwen3_8"})
    assert splash.detect_family(model_dir, launcher) == "Qwen3.8-27B"

    # Repli pur Python sans binaire natif
    inkling = _make_model(tmp_path / "ink", {"model_type": "inkling2_loop"})
    assert splash.detect_family(inkling, launcher=None) == "Inkling-2-Mini"
    qwen4 = _make_model(tmp_path / "q4", {"model_type": "qwen4_moe"})
    assert splash.detect_family(qwen4, launcher=None) == "Qwen4-35B-A3B"
    other = _make_model(tmp_path / "other", {"model_type": "llama"})
    assert splash.detect_family(other, launcher=None) is None


def test_find_draft_priority_and_mtp_ignored(tmp_path):
    model_dir = _make_model(tmp_path / "models" / "Inkling-2-Mini", {"model_type": "inkling2_loop"})
    # Un drafter MTP embarque n'est PAS un drafter DFlash2
    mtp = model_dir / "drafter"
    mtp.mkdir()
    (mtp / "config.json").write_text(json.dumps({"model_type": "qwen3_mtp"}), encoding="utf-8")

    drafts_root = tmp_path / "drafts"
    dflash = drafts_root / "Inkling-2-Mini-DFlash2"
    dflash.mkdir(parents=True)
    (dflash / "config.json").write_text(json.dumps({"model_type": "dflash2"}), encoding="utf-8")

    env = {"ODYSSAI_ONE_SPLASH_DRAFTS_DIR": str(drafts_root), "HF_HUB_CACHE": str(tmp_path / "hf")}
    assert splash.find_draft(model_dir, "Inkling-2-Mini", env=env) == dflash.resolve()

    # Si le drafter embarque est un DFlash2, il a la priorite
    (mtp / "config.json").write_text(json.dumps({"model_type": "dflash2"}), encoding="utf-8")
    assert splash.find_draft(model_dir, "Inkling-2-Mini", env=env) == mtp.resolve()


def test_find_draft_from_hf_cache(tmp_path):
    model_dir = _make_model(tmp_path / "models" / "Inkling-2-Mini", {"model_type": "inkling2_loop"})
    hf_hub = tmp_path / "hf"
    snap = hf_hub / "models--incoai--Inkling-2-Mini-DFlash2" / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text(json.dumps({"model_type": "dflash2"}), encoding="utf-8")
    refs = hf_hub / "models--incoai--Inkling-2-Mini-DFlash2" / "refs"
    refs.mkdir(parents=True)
    (refs / "main").write_text("abc123\n", encoding="utf-8")

    env = {"ODYSSAI_ONE_SPLASH_DRAFTS_DIR": str(tmp_path / "empty"), "HF_HUB_CACHE": str(hf_hub)}
    assert splash.find_draft(model_dir, "Inkling-2-Mini", env=env) == snap.resolve()


def test_build_splash_body_maps_thinking_and_sampling():
    req = {
        "id": "r1",
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 128,
        "temperature": 0.2,
        "top_k": 20,
        "enable_thinking": False,
        "reasoning_effort": "high",
    }
    body = build_splash_body(req, "thinkingmachines/Inkling-2-Mini")
    assert body["model"] == "thinkingmachines/Inkling-2-Mini"
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert body["reasoning_effort"] == "none"
    assert body["temperature"] == 0.2
    assert body["top_k"] == 20


def test_splash_backend_streams_reasoning_content_tools_and_cache():
    received: list[dict] = []

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            received.append(json.loads(self.rfile.read(length)))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"reasoning_content": "plan"}, "finish_reason": None}]},
                {"choices": [{"delta": {"content": "Bonjour"}, "finish_reason": None}]},
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {"name": "ping", "arguments": '{"x":'},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ]
                },
                {
                    "choices": [
                        {
                            "delta": {
                                "tool_calls": [{"index": 0, "function": {"arguments": "1}"}}],
                            },
                            "finish_reason": "tool_calls",
                        }
                    ]
                },
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 1000,
                        "completion_tokens": 12,
                        "prompt_tokens_details": {"cached_tokens": 960},
                    },
                },
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        backend = SplashBackend("/bin/true", "/tmp", "m", "/tmp")
        backend.port = server.server_address[1]
        events: list[dict] = []
        backend.stream_chat({"id": "req-1", "messages": [{"role": "user", "content": "hi"}]}, events.append)
    finally:
        server.shutdown()
        server.server_close()

    tokens = [e for e in events if e["event"] == "token"]
    assert tokens[0]["reasoning"] == "plan"
    assert tokens[1]["content"] == "Bonjour"
    tool_deltas = [e for e in events if e["event"] == "tool_delta"]
    assert len(tool_deltas) == 2
    done = events[-1]
    assert done["event"] == "done"
    assert done["prompt_tokens"] == 1000
    assert done["cached_tokens"] == 960
    assert done["ntoks"] == 12
    assert done["tool_calls_streamed"] == 1
    assert done["tool_calls"] == [
        {"id": "call_1", "type": "function", "function": {"name": "ping", "arguments": '{"x":1}'}}
    ]
    assert received[0]["model"] == "m"


def test_splash_400_keeps_status_message_type_and_code():
    body = json.dumps(
        {
            "error": {
                "message": "prompt exceeds the context window: 103801 tokens > 102399 maximum input tokens",
                "type": "invalid_request_error",
                "code": "context_length_exceeded",
            }
        }
    )
    assert http_error_event("r", 400, body) == {
        "event": "error",
        "id": "r",
        "status": 400,
        "error": "prompt exceeds the context window: 103801 tokens > 102399 maximum input tokens",
        "type": "invalid_request_error",
        "code": "context_length_exceeded",
    }
    assert http_error_event("r", 400, "pas du json")["status"] == 400
    assert http_error_event("r", 500, body) == {
        "event": "error",
        "id": "r",
        "error": f"splash HTTP 500: {body}",
    }


def test_chat_and_anthropic_accept_presplit_splash_tokens():
    events = [
        {"event": "token", "id": "r1", "reasoning": "reflexion", "ntoks": 1},
        {"event": "token", "id": "r1", "content": "reponse", "ntoks": 2},
        {
            "event": "done",
            "id": "r1",
            "finish_reason": "stop",
            "ntoks": 2,
            "prompt_tokens": 500,
            "cached_tokens": 480,
        },
    ]
    splitter = reasoning.Splitter("Qwen4-35B-A3B", enable_thinking=True)
    resp = chat.build_response("r1", "m", events, created=1, splitter=splitter)
    msg = resp["choices"][0]["message"]
    assert msg["reasoning_content"] == "reflexion"
    assert msg["content"] == "reponse"
    assert resp["usage"]["prompt_tokens_details"]["cached_tokens"] == 480

    anth = anthropic.build_message("msg_1", "m", events, reasoning.Splitter("Qwen4-35B-A3B", True))
    assert anth["content"][0] == {"type": "thinking", "thinking": "reflexion", "signature": ""}
    assert anth["content"][1] == {"type": "text", "text": "reponse"}
    assert anth["usage"]["cache_read_input_tokens"] == 480
    assert anth["usage"]["input_tokens"] == 20


def test_splash_runner_command_sets_slots_and_env(tmp_path):
    cmd, env = splash_runner_command(
        sys.executable,
        tmp_path / "model",
        "thinkingmachines/Inkling-2-Mini",
        tmp_path / "splash",
        tmp_path / "draft",
        cache_dir=tmp_path / "cache",
        cache_size="8G",
        slots=4,
    )
    assert cmd[0] == sys.executable
    assert cmd[1].endswith("runner_splash.py")
    assert env["RUNNER_SLOTS"] == "4"
    assert env["RUNNER_SPLASH_DISK"] == "8G"
    assert env["RUNNER_MODEL_ID"] == "thinkingmachines/Inkling-2-Mini"
    runner = Runner(cmd, env)
    assert runner.slots == 4


def test_engine_routes_supported_model_to_splash_and_falls_back(tmp_path):
    models_root = tmp_path / "models"
    inkling = _make_model(
        models_root / "thinkingmachines" / "Inkling-2-Mini",
        {"model_type": "inkling2_loop", "vision_config": {"hidden_size": 768}},
    )
    _make_model(models_root / "plain", {"model_type": "llama"})
    draft = tmp_path / "draft"
    draft.mkdir()
    launcher = _make_executable(tmp_path / "splash")

    splash_calls: list[tuple[str, str, splash.SplashTarget]] = []
    plain_calls: list[str] = []

    def splash_factory(path: str, model_id: str, target: splash.SplashTarget) -> Runner:
        splash_calls.append((path, model_id, target))
        return Runner([sys.executable, str(FAKE_RUNNER), "drafter"], {"RUNNER_SLOTS": "4"})

    def plain_factory(path: str) -> Runner:
        plain_calls.append(path)
        return Runner([sys.executable, str(FAKE_RUNNER), "gen"], {})

    def resolver(path: Path, _models_dir: Path) -> splash.SplashTarget | None:
        if path.resolve() == inkling.resolve():
            return splash.SplashTarget(launcher=launcher, family="Inkling-2-Mini", draft_dir=draft)
        return None

    cfg = Config(models_dir=models_root)
    engine = Engine(
        cfg,
        runner_factory=plain_factory,
        splash_runner_factory=splash_factory,
        splash_resolver=resolver,
        ram_bytes=lambda: 64 * 1024**3,
        decision_pythons={"mlx": sys.executable},  # volontairement sans mlxvlm !
    )
    try:
        engine.load("thinkingmachines/Inkling-2-Mini")
        assert engine.wait_loaded(10)
        assert len(splash_calls) == 1
        assert splash_calls[0][1] == "thinkingmachines/Inkling-2-Mini"
        assert engine.vision is True
        assert engine.runner is not None and engine.runner.slots == 4

        engine.load("plain")
        assert engine.wait_loaded(10)
        assert len(plain_calls) == 1
        assert engine.vision is False
    finally:
        engine.shutdown()


def test_concurrent_slots_in_supervisor_with_fake_runner():
    runner = Runner([sys.executable, str(FAKE_RUNNER), "gen"], {"RUNNER_SLOTS": "4"})
    assert runner.slots == 4
    runner.start(10)
    try:
        results: list[list[dict]] = [[], []]

        def run_one(idx: int) -> None:
            results[idx] = list(
                runner.generate({"id": f"c{idx}", "messages": [{"role": "user", "content": "hi"}]})
            )

        t0 = time.monotonic()
        threads = [threading.Thread(target=run_one, args=(i,)) for i in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert time.monotonic() - t0 < 10
        assert results[0][-1]["event"] == "done"
        assert results[1][-1]["event"] == "done"
    finally:
        runner.stop()
        assert not os.path.exists("/nonexistent-splash-check")


# --- mort de Splash en service ---------------------------------------------------------------------


def _wait_until(predicate, what: str, limit: float = 10) -> None:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"{what} non atteint en {limit} s")


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _gen(runner: Runner, rid: str) -> list[dict]:
    return list(runner.generate({"id": rid, "messages": [{"role": "user", "content": "hi"}]}))


def _http(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read())
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read())


def test_splash_death_ends_the_runner_without_waiting_for_a_request(fake_splash):
    runner = fake_splash.runner()
    runner.start(20)
    try:
        assert _gen(runner, "a")[-1]["event"] == "done"
        assert runner.error is None
        native = fake_splash.pids()[1]

        fake_splash.kill()
        _wait_until(lambda: runner.state == "error", "runner en erreur")
        _wait_until(lambda: not runner.alive, "processus runner sorti")
        _wait_until(lambda: "splash est mort" in (runner.error or ""), "cause publiee")
        assert "code -9" in runner.error
        assert "faux splash : requete servie" in runner.error  # dernieres lignes de stderr de Splash
        # Le moteur natif ne survit pas a son serveur : il garderait la memoire du modele.
        _wait_until(lambda: _gone(native), "moteur natif arrete")
        assert _gen(runner, "b") == [{"event": "error", "id": "b", "error": "runner died"}]

        runner.start(20)
        assert runner.state == "ready" and runner.error is None
        assert _gen(runner, "c")[-1]["event"] == "done"
    finally:
        runner.stop()


def test_a_requested_stop_is_not_a_splash_death(fake_splash):
    runner = fake_splash.runner()
    runner.start(20)
    server, native = fake_splash.pids()
    runner.stop()
    assert runner.state == "absent"
    assert runner.returncode == 0
    assert runner.error is None
    assert runner.events[-1] == {"event": "bye"}
    _wait_until(lambda: _gone(server) and _gone(native), "groupe Splash arrete")


def test_sigterm_to_the_runner_stops_splash_before_it_exits(fake_splash):
    # Cas mesure le 2026-12-20 : quitter l'app envoie SIGTERM au serveur et a ses sous-processus
    # (`Process.terminate`), donc au runner. Il doit arreter Splash, qui vit dans son propre groupe.
    runner = fake_splash.runner()
    runner.start(20)
    server, native = fake_splash.pids()
    proc = runner._proc
    try:
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
        _wait_until(lambda: _gone(server) and _gone(native), "groupe Splash arrete")
    finally:
        for pid in (server, native):
            if not _gone(pid):
                os.kill(pid, signal.SIGKILL)
        runner.stop()


def test_splash_death_is_published_and_requests_get_503(fake_splash, serve):
    runner = fake_splash.runner()
    runner.start(20)
    try:
        base = serve(Engine(Config(), runner=runner, model_id="m"))
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
        assert _http(f"{base}/v1/chat/completions", body)[0] == 200
        status = _http(f"{base}/v1/status")[1]
        assert (status["runner"], status["error"]) == ("ready", None)

        fake_splash.kill()
        _wait_until(lambda: _http(f"{base}/v1/status")[1]["runner"] == "error", "etat publie")
        _wait_until(lambda: "code -9" in (_http(f"{base}/v1/status")[1]["error"] or ""), "cause publiee")
        assert _http(f"{base}/v1/models")[1]["data"] == []
        # 503, et non 500 : c'est le statut que le master rejoue sur une autre machine.
        code, payload = _http(f"{base}/v1/chat/completions", body)
        assert (code, payload["error"]["type"]) == (503, "no_model_loaded")
    finally:
        runner.stop()


# --- recette splash.json ---------------------------------------------------------------------------

# Recette validee a la main sur un Mac mini M6 16 Go (Splash 1.8.2, 2026-12-19) : options de `splash serve`
# hors `--model`, `--host`, `--port` et `--no-webui` (fixes par le pont), dans l'ordre de la reference.
QWEN4_HUB = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ4_XS"
QWEN4_SERVE = [
    "--max-context",
    "47K",
    "--language-only",
    "--max-concurrent-requests",
    "1",
    "--reasoning-effort",
    "none",
    "--kv-format",
    "nvfp4",
    "--state-format",
    "bf16",
    "--ple-memory",
    "64M",
    "--max-cache-disk",
    "0",
]
QWEN4_REFERENCE = [
    "serve", "--model", QWEN4_HUB, "--host", "0.0.0.0", "--port", "8000", "--no-webui", *QWEN4_SERVE,
]  # fmt: skip


def _make_recipe(folder: Path, recipe: dict) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / splash.RECIPE_FILE).write_text(json.dumps(recipe), encoding="utf-8")
    return folder


def _without(cmd: list[str], *options: str) -> list[str]:
    """`cmd` sans les options nommees ni leur valeur."""
    out: list[str] = []
    skip = False
    for arg in cmd:
        if skip:
            skip = False
        elif arg in options:
            skip = True
        else:
            out.append(arg)
    return out


def test_hub_recipe_builds_the_reference_splash_command(tmp_path):
    folder = _make_recipe(tmp_path / "Qwen4-35B-A3B-GGUF", {"model": QWEN4_HUB, "serve": QWEN4_SERVE})
    recipe = splash.read_recipe(folder)
    backend = SplashBackend(
        "/opt/splash", str(folder), "Qwen4-35B-A3B-GGUF", None,
        cache_dir=str(tmp_path / "cache"), cache_size="16G", max_concurrent=4, recipe=recipe,
    )  # fmt: skip
    cmd = backend._build_command(8000)

    assert cmd[0] == "/opt/splash"
    # La ligne de reference, au loopback du pont pres (hote, port, cle, liberation au repos).
    assert _without(cmd[1:], "--host", "--port", "--api-key", "--idle-release") == _without(
        QWEN4_REFERENCE, "--host", "--port"
    )
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1"
    # Une seule concurrence (celle de la recette), aucun cache SSD, ni poids ni brouillon locaux.
    assert cmd.count("--max-concurrent-requests") == 1 and cmd.count("--max-cache-disk") == 1
    for absent in ("--model-dir", "--draft-model", "--persistent-cache", "--cache-dir"):
        assert absent not in cmd
    # Splash repond sous l'id du Hub : c'est lui que le pont lui demande.
    assert build_splash_body({"messages": []}, backend.model_id)["model"] == QWEN4_HUB


def test_local_model_without_recipe_keeps_its_command(tmp_path):
    backend = SplashBackend(
        "/opt/splash", "/models/m", "m", "/drafts/d",
        cache_dir=str(tmp_path / "cache"), cache_size="16G", max_concurrent=4,
    )  # fmt: skip
    backend.api_key = "k"
    assert backend._build_command(9) == [
        "/opt/splash", "serve", "--model", "m", "--model-dir", "/models/m", "--draft-model", "/drafts/d",
        "--host", "127.0.0.1", "--port", "9", "--api-key", "k", "--idle-release", "off", "--no-webui",
        "--max-concurrent-requests", "4",
        "--persistent-cache", "--cache-dir", str(tmp_path / "cache"), "--max-cache-disk", "16G",
    ]  # fmt: skip
    no_cache = SplashBackend("/opt/splash", "/models/m", "m", "/drafts/d", cache_size="0")
    assert no_cache._build_command(9)[-2:] == ["--max-cache-disk", "0"]


def test_local_model_recipe_adds_its_options(tmp_path):
    folder = _make_recipe(tmp_path / "m", {"serve": ["--max-context", "64K"]})
    backend = SplashBackend("/opt/splash", str(folder), "m", "/drafts/d", recipe=splash.read_recipe(folder))
    cmd = backend._build_command(9)
    assert cmd[2:8] == ["--model", "m", "--model-dir", str(folder), "--draft-model", "/drafts/d"]
    assert cmd[-2:] == ["--max-context", "64K"]
    assert cmd[cmd.index("--max-concurrent-requests") + 1] == "4"


def test_recipe_refusals(tmp_path):
    def refused(recipe: object) -> str:
        folder = tmp_path / f"r{len(list(tmp_path.iterdir()))}"
        folder.mkdir()
        (folder / splash.RECIPE_FILE).write_text(json.dumps(recipe), encoding="utf-8")
        try:
            splash.read_recipe(folder)
        except splash.RecipeError as err:
            return str(err)
        raise AssertionError(f"recette acceptee : {recipe}")

    assert "--port" in refused({"serve": ["--port", "8000"]})
    assert "--model-dir" in refused({"serve": ["--model-dir=/x"]})
    assert "--max-concurrent-requests" in refused({"serve": ["--max-concurrent-requests", "deux"]})
    assert "OWNER/REPO" in refused({"model": "qwen4"})
    assert '"serve"' in refused({"serve": "--language-only"})
    assert '"model" et "serve"' in refused({"modele": QWEN4_HUB})
    assert splash.read_recipe(tmp_path / "absent") is None
    assert splash.SplashRecipe(serve_args=("--max-concurrent-requests=2",)).slots == 2


def test_hub_recipe_resolves_without_weights_family_or_draft(tmp_path):
    models_root = tmp_path / "models"
    recipe = {"model": QWEN4_HUB, "serve": QWEN4_SERVE}
    folder = _make_recipe(models_root / "unsloth" / "Qwen4-35B-A3B-GGUF", recipe)
    launcher = _make_executable(tmp_path / "splash")

    target = splash.resolve_target(folder, models_root, launcher=launcher)
    assert target is not None
    assert (target.family, target.draft_dir, target.slots) == (None, None, 1)
    assert target.recipe.hub_model == QWEN4_HUB
    # La recette seule fait un modele de la liste : le master la propage aux replicas comme tout modele.
    from one import models

    assert [item["id"] for item in models.scan(models_root)] == ["unsloth/Qwen4-35B-A3B-GGUF"]

    model_id = "unsloth/Qwen4-35B-A3B-GGUF"
    cmd, env = splash_runner_command(sys.executable, folder, model_id, launcher, None, slots=target.slots)
    assert "RUNNER_DRAFT_MODEL" not in env
    assert Runner(cmd, env).slots == 1


def test_engine_loads_a_hub_recipe_through_splash_or_refuses_it(tmp_path):
    models_root = tmp_path / "models"
    _make_recipe(models_root / "qwen4", {"model": QWEN4_HUB, "serve": QWEN4_SERVE})
    launcher = _make_executable(tmp_path / "splash")
    calls: list[splash.SplashTarget] = []

    def splash_factory(_path: str, _model_id: str, target: splash.SplashTarget) -> Runner:
        calls.append(target)
        return Runner([sys.executable, str(FAKE_RUNNER), "gen"], {"RUNNER_SLOTS": str(target.slots)})

    def make(resolver) -> Engine:
        return Engine(
            Config(models_dir=models_root),
            runner_factory=lambda _p: Runner([sys.executable, str(FAKE_RUNNER), "gen"], {}),
            splash_runner_factory=splash_factory,
            splash_resolver=resolver,
            ram_bytes=lambda: 16 * 1024**3,
        )

    engine = make(lambda path, models_dir: splash.resolve_target(path, models_dir, launcher=launcher))
    try:
        engine.load("qwen4")
        assert engine.wait_loaded(10)
        assert engine.runner is not None and engine.runner.slots == 1
        assert calls[0].recipe.hub_model == QWEN4_HUB
    finally:
        engine.shutdown()

    from one.app import SplashRecipeRefused

    for resolver in (
        lambda _path, _models_dir: None,  # Splash absent de ce Mac
        lambda _path, _models_dir: (_ for _ in ()).throw(splash.RecipeError("recette fausse")),
    ):
        engine = make(resolver)
        try:
            try:
                engine.load("qwen4")
            except SplashRecipeRefused:
                pass
            else:
                raise AssertionError("chargement accepte")
        finally:
            engine.shutdown()


def test_runner_starts_splash_on_a_hub_recipe_without_draft(tmp_path):
    folder = _make_recipe(tmp_path / "qwen4", {"model": QWEN4_HUB, "serve": QWEN4_SERVE})
    argv_file = tmp_path / "argv.json"
    fake = Path(__file__).resolve().parent / "fake_splash.py"
    record = f'import json, sys; json.dump(sys.argv[1:], open("{argv_file}", "w"))'
    launcher = _make_executable(
        tmp_path / "splash",
        f'#!/bin/sh\n"{sys.executable}" -c \'{record}\' "$@"\nexec "{sys.executable}" "{fake}" "$@"\n',
    )
    cmd, env = splash_runner_command(sys.executable, folder, "qwen4", launcher, None, slots=1)
    runner = Runner(cmd, {**env, "FAKE_SPLASH_PIDS": str(tmp_path / "pids")})
    runner.start(20)
    try:
        assert runner.state == "ready", runner.error
        assert _gen(runner, "a")[-1]["event"] == "done"
        argv = json.loads(argv_file.read_text(encoding="utf-8"))
        assert _without(argv, "--host", "--port", "--api-key", "--idle-release") == _without(
            QWEN4_REFERENCE, "--host", "--port"
        )
    finally:
        runner.stop()
