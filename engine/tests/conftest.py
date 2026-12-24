"""Shared fixtures for the chat tests: a real Runner on the fake runner, and an HTTP server."""

import os
import signal
import sys
import threading
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one.app import Engine
from one.config import Config
from one.server import make_server
from one.supervisor import Runner, splash_runner_command

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"
FAKE_SPLASH = ROOT / "engine" / "tests" / "fake_splash.py"
MODEL_ID = "fake-model"
TIMEOUT = 5


@pytest.fixture
def runner():
    """A real Runner started on the fake runner in gen mode, ready to generate."""
    made = Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1"})
    made.start(timeout_s=10)
    yield made
    made.stop(grace_s=2)


class FakeSplash:
    """The real `runner_splash.py` in front of a fake `splash serve`, which the test can kill."""

    def __init__(self, folder: Path):
        folder.mkdir()
        self._pids = folder / "pids"
        self._folder = folder
        self.launcher = folder / "splash"
        # Like the real launcher: an sh script that hands over to the server via `exec`.
        self.launcher.write_text(
            f'#!/bin/sh\nexec "{sys.executable}" "{FAKE_SPLASH}" "$@"\n', encoding="utf-8"
        )
        self.launcher.chmod(0o755)

    def runner(self, path: str | Path | None = None) -> Runner:
        model = path or self._folder
        command, env = splash_runner_command(sys.executable, model, "m", self.launcher, self._folder)
        return Runner(command, {**env, "FAKE_SPLASH_PIDS": str(self._pids)})

    def pids(self) -> tuple[int, int]:
        """Pids of the Splash server and its native engine."""
        server, native = self._pids.read_text(encoding="utf-8").split()
        return int(server), int(native)

    def kill(self) -> None:
        """Kills the Splash server the way macOS does when memory runs out."""
        os.kill(self.pids()[0], signal.SIGKILL)


@pytest.fixture
def fake_splash(tmp_path):
    return FakeSplash(tmp_path / "fake-splash")


@pytest.fixture
def serve():
    """Starts a server on an Engine and returns its base URL. Clean shutdown at the end of the test."""
    started = []

    def start(engine: Engine) -> str:
        server = make_server(engine, "127.0.0.1", 0)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        started.append((server, thread))
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server, thread in started:
        server.shutdown()
        server.server_close()
        thread.join(timeout=TIMEOUT)


@pytest.fixture
def base(runner, serve):
    """URL of a server whose loaded model is the fake runner."""
    return serve(Engine(Config(), runner=runner, model_id=MODEL_ID))


@pytest.fixture
def node(tmp_path):
    """Starts a server: `node(name, role=..., cluster_secret=..., api_key=..., runner_factory=...)`.

    Returns (engine, base). `node.stop(base)` stops this server during the test; the others are stopped at the
    end.
    """
    made: dict[str, tuple] = {}

    def build(name, role="replica", cluster_secret=None, api_key=None, runner_factory=None):
        folder = tmp_path / name
        engine = Engine(
            Config(role=role, models_dir=folder / "models", cluster_secret=cluster_secret, api_key=api_key),
            config_path=folder / "config.json",
            node_name=name,
            runner_factory=runner_factory,
        )
        srv = make_server(engine, "127.0.0.1", 0)
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        base = f"http://127.0.0.1:{srv.server_address[1]}"
        made[base] = (srv, thread)
        return engine, base

    def stop(base: str) -> None:
        srv, thread = made.pop(base)
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=TIMEOUT)

    build.stop = stop
    yield build
    for srv, thread in made.values():
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=TIMEOUT)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No network requests during tests.

    Any `urlopen` request to an address outside loopback is refused and recorded; the test fails at the
    end. The HTTPS proxy points to a closed port, for subprocesses (they inherit the environment):
    no external connection possible.
    """
    attempts: list[str] = []
    real_urlopen = urllib.request.urlopen

    def guarded(req, *args, **kwargs):
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        if urlsplit(url).hostname in ("127.0.0.1", "localhost"):
            return real_urlopen(req, *args, **kwargs)
        attempts.append(url)
        raise OSError("network request forbidden during tests")

    monkeypatch.setattr(urllib.request, "urlopen", guarded)
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    yield attempts
    assert not attempts, f"unexpected network request: {attempts}"
