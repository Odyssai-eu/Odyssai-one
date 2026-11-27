"""Fixtures partagees des tests de chat : un vrai Runner sur le faux runner, et un serveur HTTP."""

import sys
import threading
from pathlib import Path

import pytest
from one.app import Engine
from one.config import Config
from one.server import make_server
from one.supervisor import Runner

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"
MODEL_ID = "fake-model"
TIMEOUT = 5


@pytest.fixture
def runner():
    """Un vrai Runner lance sur le faux runner en mode gen, pret a generer."""
    made = Runner([sys.executable, str(FAKE), "gen"], {"MLX_WORLD_SIZE": "1"})
    made.start(timeout_s=10)
    yield made
    made.stop(grace_s=2)


@pytest.fixture
def serve():
    """Lance un serveur sur un Engine et rend son URL de base. Arret propre a la fin du test."""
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
    """URL d'un serveur dont le modele charge est le faux runner."""
    return serve(Engine(Config(), runner=runner, model_id=MODEL_ID))
