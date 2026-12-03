"""Mode decision : sonde, serveur de decision, refus de chargement, routes, mode et decouverte.

Le faux `fake_decision_serve.py` prend la place de `decision_serve.py` (meme ligne de commande) ; la sonde
passe aussi par lui. Aucun modele n'est charge, aucun paquet mlx ou torch n'est importe. Une seule exception :
`test_real_probe_refuses_empty_folder` lance le vrai `decision_serve.py --probe` (bibliotheque standard).
"""

import http.client
import json
import os
import shlex
import signal
import socket
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

import one.server as server
import pytest
from one import decision
from one.app import PYTHON_MLXVLM_ENV, Engine
from one.config import Config
from one.decision import DECISION_SERVE, DecisionError, DecisionServer
from one.supervisor import Runner

TESTS = Path(__file__).resolve().parent
FAKE = TESTS / "fake_decision_serve.py"
FAKE_RUNNER = TESTS / "fake_runner.py"
FAKE_DNS = TESTS / "fake_dns_sd.py"
TIMEOUT = 5
MESSAGES = [{"role": "user", "content": "salut"}]


# --- outils ----------------------------------------------------------------------------------


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def make_dir(root: Path, name: str, mode: str = "ok", probe: dict | str | None = None) -> str:
    """Dossier de modele factice. `probe` : contenu de `probe.json` (dict ou texte brut), absent si None."""
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "mode.txt").write_text(mode, encoding="utf-8")
    if probe is not None:
        text = probe if isinstance(probe, str) else json.dumps(probe)
        (folder / "probe.json").write_text(text, encoding="utf-8")
    return str(folder)


def probe_json(install: str = "mlx", backend: str = "letter") -> dict:
    return {
        "ok": True,
        "backend": backend,
        "install": install,
        "prompt_version": "letter-v1-semif",
        "readout": "letter-logit",
        "venv": "/opt/venv",
        "server_version": "fake",
    }


def fake_probe(path: str) -> dict:
    return decision.probe(sys.executable, path, script=FAKE)


def chat_factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE_RUNNER), mode], {"MLX_WORLD_SIZE": "1"})


def recording_factory(calls: list):
    """Fabrique de serveurs de decision : note ses arguments, lance le faux (le python recu est ignore)."""

    def factory(python: str, path: str, port: int, name: str) -> DecisionServer:
        calls.append({"python": python, "path": path, "port": port, "name": name})
        return DecisionServer(sys.executable, path, port, name, script=FAKE)

    return factory


def new_engine(tmp_path: Path, calls: list | None = None, mode: str = "decision", pythons=None, **config_kw):
    """Engine sur le faux runner de chat et le faux serveur de decision ."""
    config = Config(mode=mode, port=free_port() - 1, models_dir=tmp_path / "models", **config_kw)
    return Engine(
        config,
        runner_factory=chat_factory,
        decision_factory=recording_factory([] if calls is None else calls),
        decision_probe=fake_probe,
        decision_pythons=pythons,
        load_timeout_s=TIMEOUT,
    )


def call(base: str, method: str, path: str, payload=None) -> tuple[int, str, str]:
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"} if data is not None else {}
        conn.request(method, path, body=data, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.getheader("Content-Type") or "", resp.read().decode("utf-8")
    finally:
        conn.close()


def js(base: str, method: str, path: str, payload=None) -> tuple[int, dict]:
    status, _, raw = call(base, method, path, payload)
    return status, json.loads(raw)


def state(base: str) -> dict:
    return js(base, "GET", "/admin/state")[1]


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} non atteint en {TIMEOUT} s")


@pytest.fixture
def made(serve):
    """Construit un Engine et son serveur HTTP ; arrete chaque Engine (et son processus) a la fin du test."""
    engines: list[Engine] = []

    def build(tmp_path: Path, calls: list | None = None, **kw):
        engine = new_engine(tmp_path, calls=calls, **kw)
        engines.append(engine)
        return engine, serve(engine)

    yield build
    for engine in engines:
        engine.shutdown()


# --- sonde -----------------------------------------------------------------------------------


def test_probe_recognized_folder(tmp_path):
    folder = make_dir(tmp_path, "letter", probe=probe_json())
    result = decision.probe(sys.executable, folder, script=FAKE)
    assert result["ok"] is True
    assert (result["backend"], result["install"]) == ("letter", "mlx")


def test_probe_unknown_folder(tmp_path):
    folder = make_dir(tmp_path, "plain")
    assert decision.probe(sys.executable, folder, script=FAKE) == {
        "ok": False,
        "error": "not a decision model",
    }


def test_probe_unreadable_output_is_refused(tmp_path):
    folder = make_dir(tmp_path, "casse", probe="pas du json")
    result = decision.probe(sys.executable, folder, script=FAKE)
    assert result["ok"] is False and result["error"]


def test_probe_missing_script_is_refused(tmp_path):
    folder = make_dir(tmp_path, "d", probe=probe_json())
    result = decision.probe(sys.executable, folder, script=tmp_path / "absent.py")
    assert result["ok"] is False and result["error"]


def test_probe_missing_python_is_refused(tmp_path):
    folder = make_dir(tmp_path, "d", probe=probe_json())
    result = decision.probe(str(tmp_path / "absent-python"), folder, script=FAKE)
    assert result["ok"] is False and result["error"]


def test_real_probe_refuses_empty_folder(tmp_path):
    """Prouve que la ligne de commande reelle (`--probe <dossier>`) est la bonne."""
    assert DECISION_SERVE.name == "decision_serve.py" and DECISION_SERVE.is_file()
    empty = tmp_path / "vide"
    empty.mkdir()
    result = decision.probe(sys.executable, str(empty))
    assert result["ok"] is False
    assert isinstance(result["error"], str) and result["error"]


# --- serveur de decision ---------------------------------------------------------------------


def test_server_loads_then_ready_then_stops(tmp_path):
    folder = make_dir(tmp_path, "ok", mode="ok")
    port = free_port()
    srv = DecisionServer(sys.executable, folder, port, "alias", script=FAKE)
    assert (srv.state, srv.alive) == ("absent", False)

    body = srv.start(TIMEOUT)
    assert (srv.state, body["ok"], body["model"]) == ("ready", True, "alias")
    assert srv.alive and srv.returncode is None
    assert (srv.queue_depth, srv.last_tps) == (0, None)
    assert srv.base_url == f"http://127.0.0.1:{port}"

    srv.stop()
    assert srv.state == "absent" and not srv.alive
    assert srv.returncode is not None
    srv.stop()  # une seconde fois : sans effet, sans erreur
    assert srv.state == "absent"


def test_server_stop_closes_its_pipes(tmp_path):
    folder = make_dir(tmp_path, "ok", mode="ok")
    srv = DecisionServer(sys.executable, folder, free_port(), "alias", script=FAKE)
    srv.start(TIMEOUT)
    proc = srv._proc
    srv.stop()
    assert proc.stdout.closed and proc.stderr.closed


def test_server_load_failure_raises_message_and_leaves_no_process(tmp_path):
    folder = make_dir(tmp_path, "fail", mode="fail")
    srv = DecisionServer(sys.executable, folder, free_port(), "x", script=FAKE)
    with pytest.raises(DecisionError, match="load failed: boom"):
        srv.start(TIMEOUT)
    assert srv.state == "error"
    assert not srv.alive and srv.returncode is not None


def test_server_dying_before_listening_raises_stderr_tail(tmp_path):
    folder = make_dir(tmp_path, "die", mode="die")
    srv = DecisionServer(sys.executable, folder, free_port(), "x", script=FAKE)
    with pytest.raises(DecisionError, match="erreur au demarrage"):
        srv.start(TIMEOUT)
    assert srv.state == "error" and not srv.alive


def test_server_timeout_kills_the_process(tmp_path):
    folder = make_dir(tmp_path, "slow", mode="slow")
    srv = DecisionServer(sys.executable, folder, free_port(), "x", script=FAKE)
    with pytest.raises(DecisionError, match="délai"):
        srv.start(0.6)
    assert srv.state == "error" and not srv.alive


def test_server_missing_python_is_an_error(tmp_path):
    folder = make_dir(tmp_path, "ok", mode="ok")
    srv = DecisionServer(str(tmp_path / "absent-python"), folder, free_port(), "x", script=FAKE)
    with pytest.raises(DecisionError):
        srv.start(TIMEOUT)
    assert srv.state == "error"


# --- chargement via l'Engine et HTTP ----------------------------------------------------------


def test_decision_model_loads_and_is_served(made, tmp_path):
    calls: list = []
    engine, base = made(tmp_path, calls=calls)
    folder = make_dir(tmp_path, "dec-x", probe=probe_json())

    status, obj = js(base, "POST", "/admin/load", {"model": folder})
    assert (status, obj) == (202, {"status": "loading", "model": "dec-x"})
    assert engine.wait_loaded(TIMEOUT)

    s = state(base)
    assert (s["runner"], s["kind"], s["model"], s["error"]) == ("ready", "decision", "dec-x", None)
    assert calls == [
        {"python": sys.executable, "path": folder, "port": engine.config.port + 1, "name": "dec-x"}
    ]
    assert engine.config.model == folder

    listed = js(base, "GET", "/v1/models")[1]["data"]
    assert listed[0]["id"] == "dec-x" and listed[0]["kind"] == "decision"

    status, obj = js(engine.runner.base_url, "POST", "/v1/systemone", {"q": 1})
    assert (status, obj) == (200, {"echo": {"q": 1}, "model": "dec-x"})

    runner = engine.runner
    assert js(base, "POST", "/admin/unload") == (200, {"status": "absent"})
    assert not runner.alive
    s = state(base)
    assert (s["runner"], s["kind"], s["model"]) == ("absent", None, None)
    assert js(base, "GET", "/v1/models")[1]["data"] == []


def test_generation_is_refused_while_a_decision_model_is_loaded(made, tmp_path):
    engine, base = made(tmp_path)
    folder = make_dir(tmp_path, "dec-y", probe=probe_json())
    js(base, "POST", "/admin/load", {"model": folder})
    assert engine.wait_loaded(TIMEOUT)

    status, obj = js(base, "POST", "/v1/chat/completions", {"model": "x", "messages": MESSAGES})
    assert status == 400
    assert obj["error"]["type"] == "decision_model"
    assert "/v1/systemone" in obj["error"]["message"]

    status, obj = js(base, "POST", "/v1/messages", {"model": "x", "messages": MESSAGES, "max_tokens": 16})
    assert status == 400
    assert obj["type"] == "error" and obj["error"]["type"] == "invalid_request_error"
    assert "/v1/systemone" in obj["error"]["message"]

    assert js(base, "POST", "/admin/cancel") == (200, {"status": "ok"})


def test_failed_decision_load_sets_error_and_keeps_config_model(made, tmp_path):
    engine, base = made(tmp_path, model="avant")
    folder = make_dir(tmp_path, "dec-fail", mode="fail", probe=probe_json())
    js(base, "POST", "/admin/load", {"model": folder})
    assert engine.wait_loaded(TIMEOUT)

    s = state(base)
    assert s["runner"] == "error"
    assert "load failed: boom" in s["error"]
    assert engine.config.model == "avant"


@pytest.mark.parametrize("install", ["julia", "clm"])
def test_torch_formats_are_refused(made, tmp_path, install):
    _, base = made(tmp_path)
    folder = make_dir(tmp_path, f"torch-{install}", probe=probe_json(install=install, backend=install))
    status, obj = js(base, "POST", "/admin/load", {"model": folder})
    assert (status, obj["error"]["type"]) == (422, "format_needs_torch")


def test_unrecognized_folder_is_refused_in_decision_mode(made, tmp_path):
    _, base = made(tmp_path)
    folder = make_dir(tmp_path, "plain")
    status, obj = js(base, "POST", "/admin/load", {"model": folder})
    assert (status, obj["error"]["type"]) == (422, "not_a_decision_model")
    assert "not a decision model" in obj["error"]["message"]


def test_mlxvlm_backend_without_interpreter_is_refused(made, tmp_path, monkeypatch):
    monkeypatch.delenv(PYTHON_MLXVLM_ENV, raising=False)
    _, base = made(tmp_path)  # pythons par defaut : pas de mlxvlm
    folder = make_dir(tmp_path, "d1", probe=probe_json(install="mlxvlm", backend="d1"))
    status, obj = js(base, "POST", "/admin/load", {"model": folder})
    assert (status, obj["error"]["type"]) == (422, "decision_backend_not_installed")
    assert "d1" in obj["error"]["message"] and "mlxvlm" in obj["error"]["message"]


def test_configured_mlxvlm_interpreter_is_handed_to_the_factory(made, tmp_path):
    calls: list = []
    pythons = {"mlx": sys.executable, "mlxvlm": "/opt/fake/python-mlxvlm"}
    engine, base = made(tmp_path, calls=calls, pythons=pythons)
    folder = make_dir(tmp_path, "d1-ok", probe=probe_json(install="mlxvlm", backend="d1"))
    status, _ = js(base, "POST", "/admin/load", {"model": folder})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    assert calls[0]["python"] == "/opt/fake/python-mlxvlm"
    assert state(base)["runner"] == "ready"


def test_environment_variable_sets_the_mlxvlm_interpreter(tmp_path, monkeypatch):
    monkeypatch.setenv(PYTHON_MLXVLM_ENV, "/opt/env/python")
    assert Engine(Config()).decision_pythons == {"mlx": sys.executable, "mlxvlm": "/opt/env/python"}
    monkeypatch.setenv(PYTHON_MLXVLM_ENV, "")
    assert Engine(Config()).decision_pythons == {"mlx": sys.executable}


@pytest.mark.parametrize("mode", ["normal", "replica"])
def test_decision_model_is_refused_outside_decision_mode(made, tmp_path, mode):
    _, base = made(tmp_path, mode=mode)
    folder = make_dir(tmp_path, "dec-z", probe=probe_json())
    status, obj = js(base, "POST", "/admin/load", {"model": folder})
    assert (status, obj["error"]["type"]) == (422, "decision_model_needs_decision_mode")
    assert "load" not in [e["kind"] for e in js(base, "GET", "/admin/activity")[1]["events"]]


def test_refusals_write_no_load_event(made, tmp_path):
    _, base = made(tmp_path)
    for folder in (
        make_dir(tmp_path, "a"),
        make_dir(tmp_path, "b", probe=probe_json(install="clm", backend="clm")),
    ):
        assert js(base, "POST", "/admin/load", {"model": folder})[0] == 422
    assert js(base, "GET", "/admin/activity")[1]["events"] == []


def test_decision_model_is_never_propagated_to_replicas(made, tmp_path, monkeypatch):
    engine, base = made(tmp_path, role="master")
    sent: list = []
    monkeypatch.setattr(engine.fleet, "propagate", lambda *args: sent.append(args))
    folder = make_dir(tmp_path, "dec-m", probe=probe_json())
    js(base, "POST", "/admin/load", {"model": folder})
    assert engine.wait_loaded(TIMEOUT)
    assert state(base)["runner"] == "ready"
    assert sent == []


def test_autoload_refusal_is_recorded_not_raised(tmp_path):
    folder = make_dir(tmp_path, "plain")
    engine = new_engine(tmp_path, model=folder, autoload=True)
    engine.startup()
    assert engine.error and "not a decision model" in engine.error
    assert engine.runner is None


def test_non_decision_folder_still_loads_in_normal_mode(serve, tmp_path):
    """Non-regression : sans sonde injectee, le vrai decision_serve.py rend ok: false, le runner charge."""
    engine = Engine(
        Config(mode="normal", models_dir=tmp_path / "models"),
        runner_factory=chat_factory,
        load_timeout_s=TIMEOUT,
    )
    base = serve(engine)
    folder = make_dir(tmp_path, "chat", mode="gen")
    status, _ = js(base, "POST", "/admin/load", {"model": folder})
    assert status == 202
    assert engine.wait_loaded(TIMEOUT)
    s = state(base)
    assert (s["runner"], s["kind"]) == ("ready", "chat")
    engine.shutdown()


# --- POST /admin/mode -------------------------------------------------------------------------


def test_admin_mode_changes_and_saves(serve, tmp_path):
    config_path = tmp_path / "config.json"
    engine = Engine(Config(models_dir=tmp_path / "models"), config_path=config_path)
    base = serve(engine)
    assert js(base, "POST", "/admin/mode", {"mode": "decision"}) == (200, {"mode": "decision"})
    assert engine.config.mode == "decision"
    assert json.loads(config_path.read_text(encoding="utf-8"))["mode"] == "decision"
    assert js(base, "GET", "/admin/config")[1]["mode"] == "decision"


@pytest.mark.parametrize("payload", [{"mode": "bogus"}, {}])
def test_admin_mode_rejects_invalid_values(serve, tmp_path, payload):
    engine = Engine(Config(models_dir=tmp_path / "models"))
    base = serve(engine)
    status, obj = js(base, "POST", "/admin/mode", payload)
    assert (status, obj["error"]["type"]) == (400, "invalid_request_error")
    assert engine.config.mode == "normal"


def test_admin_mode_is_busy_with_a_loaded_model(serve, runner, tmp_path):
    engine = Engine(Config(models_dir=tmp_path / "models"), runner=runner, model_id="fake-model")
    base = serve(engine)
    status, obj = js(base, "POST", "/admin/mode", {"mode": "decision"})
    assert (status, obj["error"]["type"]) == (409, "busy")
    assert "décharger" in obj["error"]["message"]
    assert engine.config.mode == "normal"


def test_admin_mode_is_refused_from_outside_loopback(serve, tmp_path, monkeypatch):
    engine = Engine(Config(models_dir=tmp_path / "models"))
    base = serve(engine)
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    status, obj = js(base, "POST", "/admin/mode", {"mode": "decision"})
    assert (status, obj["error"]["type"]) == (403, "forbidden")
    assert engine.config.mode == "normal"


@pytest.fixture
def fake_dns(tmp_path, monkeypatch):
    """Lanceur `dns-sd` factice (script sh qui fait `exec` du faux). Rend (lanceur, dossier d'etat)."""
    state_dir = tmp_path / "dns-state"
    state_dir.mkdir()
    monkeypatch.setenv("FAKE_DNS_SD_DIR", str(state_dir))
    launcher = tmp_path / "dns-sd"
    launcher.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE_DNS))} "$@"\n', encoding="utf-8"
    )
    launcher.chmod(0o755)
    yield str(launcher), state_dir
    for pid in alive_pids(state_dir):  # filet de securite : rien ne survit a un test
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def alive_pids(state_dir: Path, kind: str | None = None) -> list[int]:
    """Pids encore vivants des faux `dns-sd` (R, B ou L ; tous si `kind` vaut None)."""
    folder = state_dir / "pids"
    if not folder.exists():
        return []
    alive = []
    for entry in folder.iterdir():
        label, _, pid = entry.name.partition("-")
        if kind is not None and label != kind:
            continue
        try:
            os.kill(int(pid), 0)
        except ProcessLookupError:
            continue
        alive.append(int(pid))
    return alive


def test_admin_mode_replica_starts_and_leaves_discovery(serve, tmp_path, fake_dns):
    launcher, state_dir = fake_dns
    engine = Engine(Config(models_dir=tmp_path / "models"), dns_sd=launcher, node_name="Moi")
    base = serve(engine)
    try:
        assert js(base, "POST", "/admin/mode", {"mode": "replica"}) == (200, {"mode": "replica"})
        wait_until(lambda: len(alive_pids(state_dir, "R")) == 1, "annonce Bonjour lancee")
        wait_until(lambda: len(alive_pids(state_dir, "B")) == 1, "navigation Bonjour lancee")

        assert js(base, "POST", "/admin/mode", {"mode": "normal"}) == (200, {"mode": "normal"})
        assert engine.advertiser is None and engine.browser is None
        wait_until(lambda: alive_pids(state_dir) == [], "plus aucun faux dns-sd")
    finally:
        engine.shutdown()


def test_d3_folder_with_python_files_loads_without_code_confirmation(made, tmp_path):
    """Le chargeur d3 n'execute aucun fichier du dossier du modele : pas de 428 pour ses `.py`."""
    calls: list = []
    engine, base = made(tmp_path, calls=calls, pythons={"mlx": sys.executable, "mlxvlm": sys.executable})
    folder = make_dir(tmp_path, "d3-x", probe=probe_json(install="mlxvlm", backend="d3"))
    (Path(folder) / "d3_engine.py").write_text("raise SystemExit('jamais importe')\n", encoding="utf-8")
    status, _ = js(base, "POST", "/admin/load", {"model": folder})
    assert status == 202
    assert engine.wait_loaded(5)
    assert state(base)["runner"] == "ready"


def test_other_decision_backends_with_python_files_still_need_confirmation(made, tmp_path):
    engine, base = made(tmp_path)
    folder = make_dir(tmp_path, "letter-x", probe=probe_json())
    (Path(folder) / "custom.py").write_text("x = 1\n", encoding="utf-8")
    status, body = js(base, "POST", "/admin/load", {"model": folder})
    assert status == 428
    assert body["error"]["type"] == "untrusted_model_code"


def test_score_answer_carries_its_legend():
    """Le contrat systemone d'un score porte `legend` (niveau -> critere) : LiteLLM le refuse sans."""
    sys.path.insert(0, str(Path(DECISION_SERVE).parent))
    try:
        import decision_serve
    finally:
        sys.path.pop(0)
    q = {"type": "score", "instructions": "x", "criteria": ["mauvaise", "moyenne", "bonne"]}
    a = decision_serve.format_answer(q, {"0": 0.1, "1": 0.2, "2": 0.7})
    assert a["legend"] == {"0": "mauvaise", "1": "moyenne", "2": "bonne"}
    assert a["score"] == 2 and a["probabilities"] == {"0": 0.1, "1": 0.2, "2": 0.7}
    choice = decision_serve.format_answer({"type": "choice"}, {"oui": 0.9, "non": 0.1})
    assert "legend" not in choice and choice["choice"] == "oui"
