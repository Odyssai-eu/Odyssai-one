"""Tests for the external Neutrino-2 engine (launcher `fermion`): detection, command, Engine routing, bridge.

No model, no network: a fake `fermion` (the fake `splash serve` from fake_splash.py, preceded by an
argv and environment recorder) behind the real `runner_neutrino.py`.
"""

from __future__ import annotations

import json
import os
import signal
import stat
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
from one import models, neutrino, sync_master
from one.app import Engine, NeutrinoEngineMissing
from one.config import Config
from one.runner_neutrino import NeutrinoBackend
from one.supervisor import Runner, neutrino_runner_command

TESTS = Path(__file__).resolve().parent
FAKE_RUNNER = TESTS / "fake_runner.py"
FAKE_SPLASH = TESTS / "fake_splash.py"
MODEL_ID = "Neutrino-2"
DRAFT_V4 = "neutrino-2-draft-mac-v4.weights"
DRAFT_V3 = "neutrino-2-draft-mac.weights"
ENV_OFF = {"ODYSSAI_ONE_FERMION": "off"}


def _executable(path: Path, body: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def _neutrino_folder(folder: Path, drafts: tuple[str, ...] = ()) -> Path:
    """Neutrino-2 folder: config, `.weights` weights, and `drafter/` (config and `drafts` drafts)."""
    folder.mkdir(parents=True)
    (folder / "config.json").write_text(json.dumps({"model_type": "neutrino2"}), encoding="utf-8")
    (folder / neutrino.WEIGHTS).write_bytes(b"0" * 16)
    if drafts:
        drafter = folder / "drafter"
        drafter.mkdir()
        (drafter / "config.json").write_text(json.dumps({"model_type": "neutrino2_draft"}), encoding="utf-8")
        for name in drafts:
            (drafter / name).write_bytes(b"0" * 8)
    return folder


def _fake_fermion(tmp_path: Path) -> Path:
    """Fake `fermion` launcher: records argv and environment in `FAKE_FERMION_RECORD`, then becomes the fake
    server (`os.execv` keeps the pid)."""
    record_py = tmp_path / "record.py"
    record_py.write_text(
        "import json, os, sys\n"
        "keys = ('FERMION_NEUTRINO2_MODEL', 'FERMION_NEUTRINO2_SPEC', 'FERMION_HOME',\n"
        "        'FERMION_NO_PREFIX_AUTOWARM', 'HF_HUB_OFFLINE', 'PYTHONPATH')\n"
        "with open(os.environ['FAKE_FERMION_RECORD'], 'w', encoding='utf-8') as out:\n"
        "    json.dump({'argv': sys.argv[1:], 'env': {k: os.environ.get(k) for k in keys}}, out)\n"
        f"os.execv(sys.executable, [sys.executable, {str(FAKE_SPLASH)!r}, *sys.argv[1:]])\n",
        encoding="utf-8",
    )
    return _executable(
        tmp_path / "bin" / "fermion", f'#!/bin/sh\nexec "{sys.executable}" "{record_py}" "$@"\n'
    )


def _runner(tmp_path: Path, folder: Path, launcher: Path) -> Runner:
    """Real Neutrino-2 runner on the fake `fermion`, with the launcher and the folder's draft."""
    target = neutrino.resolve_target(folder, launcher=launcher)
    cmd, env = neutrino_runner_command(
        sys.executable,
        folder,
        MODEL_ID,
        target.launcher,
        target.weights,
        target.draft,
        tmp_path / "home",
    )
    extra = {"FAKE_SPLASH_PIDS": str(tmp_path / "pids"), "FAKE_FERMION_RECORD": str(tmp_path / "record.json")}
    return Runner(cmd, {**env, **extra})


def _recorded(tmp_path: Path) -> dict:
    return json.loads((tmp_path / "record.json").read_text(encoding="utf-8"))


def _pids(tmp_path: Path) -> tuple[int, int]:
    server, native = (tmp_path / "pids").read_text(encoding="utf-8").split()
    return int(server), int(native)


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def _wait_until(predicate, what: str, limit: float = 10) -> None:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"{what} not reached within {limit} s")


def _gen(runner: Runner, rid: str) -> list[dict]:
    return list(runner.generate({"id": rid, "messages": [{"role": "user", "content": "hi"}]}))


def _no_splash(_path, _models_dir):
    raise AssertionError("Splash must not be consulted for a Neutrino-2")


def test_launcher_lookup_and_disable(tmp_path):
    exe = _executable(tmp_path / "fermion", "#!/bin/sh\nexit 0\n")
    assert neutrino.find_launcher({"ODYSSAI_ONE_FERMION": str(exe)}) == exe
    for off in ("off", "0", "false"):
        assert neutrino.find_launcher({"ODYSSAI_ONE_FERMION": off}) is None
    # An explicit missing path does not fall back to PATH or the usual locations.
    assert neutrino.find_launcher({"ODYSSAI_ONE_FERMION": str(tmp_path / "absent")}) is None
    assert neutrino.find_launcher({"PATH": str(exe.parent)}) == exe


def test_detection_and_engine_missing(tmp_path):
    folder = _neutrino_folder(tmp_path / "n")
    assert neutrino.is_neutrino(folder)
    with pytest.raises(neutrino.EngineMissing, match="uv tool install fermion-research"):
        neutrino.resolve_target(folder, env=ENV_OFF)
    (folder / neutrino.WEIGHTS).unlink()
    assert not neutrino.is_neutrino(folder)
    assert neutrino.resolve_target(folder, env=ENV_OFF) is None
    other = tmp_path / "other"
    other.mkdir()
    (other / "config.json").write_text(json.dumps({"model_type": "llama"}), encoding="utf-8")
    (other / neutrino.WEIGHTS).write_bytes(b"0")
    assert not neutrino.is_neutrino(other)


def test_draft_prefers_v4_then_v3_then_none(tmp_path):
    both = _neutrino_folder(tmp_path / "both", drafts=(DRAFT_V3, DRAFT_V4))
    assert neutrino.find_draft(both) == (both / "drafter" / DRAFT_V4).resolve()
    old = _neutrino_folder(tmp_path / "old", drafts=(DRAFT_V3,))
    assert neutrino.find_draft(old) == (old / "drafter" / DRAFT_V3).resolve()
    bare = _neutrino_folder(tmp_path / "bare")
    assert neutrino.find_draft(bare) is None
    assert neutrino.resolve_target(bare, launcher=tmp_path / "fermion").draft is None


def test_scan_lists_the_folder_and_skips_one_without_weights(tmp_path):
    root = tmp_path / "models"
    _neutrino_folder(root / MODEL_ID, drafts=(DRAFT_V4,))
    broken = root / "Broken"
    broken.mkdir()
    (broken / "config.json").write_text(json.dumps({"model_type": "neutrino2"}), encoding="utf-8")
    items = models.scan(root)
    assert [item["id"] for item in items] == [MODEL_ID]
    assert items[0]["model_type"] == "neutrino2"
    assert items[0]["vision"] is False
    assert models.resolve(root, MODEL_ID) == (root / MODEL_ID).resolve()


def test_fermion_gets_the_reference_command_and_env_without_draft(tmp_path):
    launcher = _fake_fermion(tmp_path)
    folder = _neutrino_folder(tmp_path / "models" / MODEL_ID)
    runner = _runner(tmp_path, folder, launcher)
    runner.start(20)
    try:
        ready = runner.ready
        assert {k: ready[k] for k in ("speculative", "mtp", "drafter", "backend")} == {
            "speculative": False,
            "mtp": False,
            "drafter": None,
            "backend": "neutrino",
        }
        seen = _recorded(tmp_path)
    finally:
        runner.stop()
    argv = seen["argv"]
    assert argv[:2] == ["serve", "neutrino-2"]
    assert argv[2:4] == ["--host", "127.0.0.1"]
    assert argv[4] == "--port" and argv[6] == "--api-key" and len(argv[7]) >= 32
    assert argv[8:] == ["--ctx", "131k", "--no-spec"]
    assert seen["env"] == {
        "FERMION_NEUTRINO2_MODEL": str((folder / neutrino.WEIGHTS).resolve()),
        "FERMION_NEUTRINO2_SPEC": None,
        "FERMION_HOME": str((tmp_path / "home").resolve()),
        "FERMION_NO_PREFIX_AUTOWARM": "1",
        "HF_HUB_OFFLINE": "1",
        "PYTHONPATH": None,  # fermion's Python does not inherit the app's
    }


def test_fermion_gets_the_v4_draft_without_no_spec(tmp_path):
    launcher = _fake_fermion(tmp_path)
    folder = _neutrino_folder(tmp_path / "models" / MODEL_ID, drafts=(DRAFT_V3, DRAFT_V4))
    runner = _runner(tmp_path, folder, launcher)
    runner.start(20)
    try:
        ready = runner.ready
        assert ready["speculative"] is True and ready["drafter"] == {"kind": "eagle3"}
        assert _gen(runner, "a")[-1]["event"] == "done"
        seen = _recorded(tmp_path)
    finally:
        runner.stop()
    assert seen["argv"][8:] == ["--ctx", "131k"]
    assert seen["env"]["FERMION_NEUTRINO2_SPEC"] == str((folder / "drafter" / DRAFT_V4).resolve())


def test_engine_routes_neutrino_before_batch_drafter_and_splash(tmp_path):
    root = tmp_path / "models"
    folder = _neutrino_folder(root / MODEL_ID, drafts=(DRAFT_V4,))
    launcher = _fake_fermion(tmp_path)
    calls: dict[str, list] = {"neutrino": [], "plain": [], "batch": [], "drafter": []}

    def plain(path):
        calls["plain"].append(path)
        return Runner([sys.executable, str(FAKE_RUNNER), "gen"], {})

    def batch(path):
        calls["batch"].append(path)
        return Runner([sys.executable, str(FAKE_RUNNER), "gen"], {})

    def drafter(python, path, draft):
        calls["drafter"].append(path)
        return Runner([sys.executable, str(FAKE_RUNNER), "gen"], {})

    def neutrino_factory(path, model_id, target):
        calls["neutrino"].append((path, model_id, target))
        return Runner([sys.executable, str(FAKE_RUNNER), "gen"], {})

    engine = Engine(
        Config(models_dir=root, batch=True),  # batch is requested: Neutrino-2 ignores it
        runner_factory=plain,
        batch_runner_factory=batch,
        drafter_runner_factory=drafter,
        neutrino_runner_factory=neutrino_factory,
        neutrino_resolver=lambda path: neutrino.resolve_target(path, launcher=launcher),
        splash_resolver=_no_splash,
        ram_bytes=lambda: 64 * 1024**3,
        decision_pythons={"mlx": sys.executable},  # no mlxvlm: a drafter would make the load fail
    )
    try:
        engine.load(MODEL_ID)
        assert engine.wait_loaded(10)
        [(_path, model_id, target)] = calls["neutrino"]
        assert model_id == MODEL_ID
        assert target.draft == (folder / "drafter" / DRAFT_V4).resolve()
        assert calls["plain"] == [] and calls["batch"] == [] and calls["drafter"] == []
        assert engine.vision is False
        credit = "Powered by Neutrino, Fermion Research"
        assert engine.state()["attribution"] == credit and engine.status()["attribution"] == credit
        loads = [event for event in engine.activity.since() if event["kind"] == "load"]
        assert loads[-1]["detail"]["backend"] == "neutrino"
        engine.unload()
        assert engine.state()["attribution"] is None
    finally:
        engine.shutdown()


def test_missing_fermion_refuses_the_load_with_its_type(tmp_path):
    root = tmp_path / "models"
    _neutrino_folder(root / MODEL_ID)
    engine = Engine(
        Config(models_dir=root),
        neutrino_resolver=lambda path: neutrino.resolve_target(path, env=ENV_OFF),
        splash_resolver=_no_splash,
        ram_bytes=lambda: 64 * 1024**3,
        decision_pythons={"mlx": sys.executable},
    )
    try:
        with pytest.raises(NeutrinoEngineMissing, match="fermion") as info:
            engine.load(MODEL_ID)
        assert info.value.type == "neutrino_engine_missing"
        assert engine.runner is None
    finally:
        engine.shutdown()


def test_runner_answers_requests_and_sigterm_stops_fermion(tmp_path):
    launcher = _fake_fermion(tmp_path)
    folder = _neutrino_folder(tmp_path / "models" / MODEL_ID)
    runner = _runner(tmp_path, folder, launcher)
    runner.start(20)
    server, native = _pids(tmp_path)
    proc = runner._proc
    try:
        events = _gen(runner, "a")
        assert any(event.get("content") == "hello" for event in events)
        assert events[-1]["event"] == "done"
        # Quitting the app sends SIGTERM to the runner: it must stop fermion, which lives in its own group.
        os.kill(proc.pid, signal.SIGTERM)
        proc.wait(timeout=20)
        _wait_until(lambda: _gone(server) and _gone(native), "fermion stopped")
    finally:
        for pid in (server, native):
            if not _gone(pid):
                os.kill(pid, signal.SIGKILL)
        runner.stop()


def test_replica_manifest_carries_weights_and_drafter(tmp_path):
    folder = _neutrino_folder(tmp_path / MODEL_ID, drafts=(DRAFT_V4,))
    files = set(sync_master.model_files(folder))
    assert {neutrino.WEIGHTS, "drafter/config.json", f"drafter/{DRAFT_V4}"} <= files


def test_a_fermion_error_names_fermion_not_splash():
    from one.runner_splash import http_error_event

    assert http_error_event("a", 503, "busy", "fermion")["error"] == "fermion HTTP 503: busy"
    assert http_error_event("a", 503, "busy")["error"] == "splash HTTP 503: busy"
    refusal = json.dumps({"error": {"message": "too long", "code": "context_length_exceeded"}})
    event = http_error_event("a", 400, refusal, "fermion")
    assert (event["status"], event["error"], event["code"]) == (400, "too long", "context_length_exceeded")


def test_cancel_reaches_an_engine_that_answers_with_connection_close():
    """fermion answers with `Connection: close`: http.client then drops it, and closing it no longer
    cuts anything. Cancellation must still reach the engine, which serves one request at a time."""
    left = threading.Event()

    class Endless(BaseHTTPRequestHandler):
        def log_message(self, format, *args):  # noqa: A002
            pass

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Connection", "close")
            self.end_headers()
            chunk = json.dumps({"choices": [{"delta": {"content": "mot "}}]})
            try:
                for _ in range(500):
                    self.wfile.write(f"data: {chunk}\n\n".encode())
                    time.sleep(0.01)
            except OSError:
                left.set()

    server = ThreadingHTTPServer(("127.0.0.1", 0), Endless)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    backend = NeutrinoBackend("fermion", "/m", MODEL_ID, "/m/w", None, "/h")
    backend.port = server.server_address[1]
    events: list[dict] = []
    first = threading.Event()

    def emit(event: dict) -> None:
        events.append(event)
        first.set()

    request = {"id": "a", "messages": [{"role": "user", "content": "hi"}]}
    worker = threading.Thread(target=backend.stream_chat, args=(request, emit), daemon=True)
    worker.start()
    try:
        assert first.wait(5)
        backend.cancel("a")
        worker.join(2)
        assert not worker.is_alive(), "the request continues after cancellation"
        assert events[-1]["event"] == "done" and events[-1]["finish_reason"] == "cancelled"
        assert left.wait(2), "the engine did not see the client leave"
    finally:
        server.shutdown()
        server.server_close()
