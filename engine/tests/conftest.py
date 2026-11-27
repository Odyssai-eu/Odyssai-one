"""Fixtures partagees des tests de chat : un vrai Runner sur le faux runner, et un serveur HTTP."""

import sys
import threading
import urllib.request
from pathlib import Path
from urllib.parse import urlsplit

import one.catalog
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


@pytest.fixture
def node(tmp_path):
    """Lance un serveur : `node(name, role=..., cluster_secret=..., api_key=..., runner_factory=...)`.

    Rend (engine, base). `node.stop(base)` arrete ce serveur en cours de test ; les autres le sont a la fin.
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


@pytest.fixture
def catalog_net():
    """Marque un test qui exerce le catalogue pour de vrai (test_catalog). Ailleurs, refresh est coupe."""
    return True


@pytest.fixture(autouse=True)
def no_catalog_network(request, monkeypatch):
    """Aucune requete reseau pendant les tests.

    `Engine.startup` lance un refresh vers `catalog_url` (GitHub par defaut). Hors `catalog_net`, ce refresh
    est neutralise : il rend False sans toucher au reseau. Toute requete `urlopen` vers une adresse hors
    boucle locale est refusee et notee ; le test echoue a la fin. Le proxy HTTPS pointe sur un port ferme,
    pour les sous-processus (ils heritent de l'environnement) : aucune connexion externe possible.
    """
    attempts: list[str] = []
    if "catalog_net" not in request.fixturenames:

        def refresh_off(self) -> bool:
            return False

        monkeypatch.setattr(one.catalog.Catalog, "refresh", refresh_off)
    real_urlopen = urllib.request.urlopen

    def guarded(req, *args, **kwargs):
        url = req.full_url if isinstance(req, urllib.request.Request) else str(req)
        if urlsplit(url).hostname in ("127.0.0.1", "localhost"):
            return real_urlopen(req, *args, **kwargs)
        attempts.append(url)
        raise OSError("requete reseau interdite pendant les tests")

    monkeypatch.setattr(urllib.request, "urlopen", guarded)
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:9")
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    yield attempts
    assert not attempts, f"requete reseau non attendue : {attempts}"
