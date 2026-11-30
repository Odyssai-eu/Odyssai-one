"""Activite en direct du superviseur : compteurs par requete, sommes en lot, debit, remise a zero."""

import queue
import sys
import threading
import time
from pathlib import Path

import pytest
from one.app import ACTIVITY_REPOS, Engine
from one.config import Config
from one.supervisor import FENETRE_DEBIT_S, Runner

ROOT = Path(__file__).resolve().parents[2]
FAKE = ROOT / "engine" / "tests" / "fake_runner.py"
REPOS = {"active": 0, "waiting": 0, "prefill": None, "decode_tokens": 0, "tps": None}


class Horloge:
    """Horloge injectee : `avance` deplace le temps sans attendre."""

    def __init__(self, t=0.0):
        self.t = t

    def __call__(self):
        return self.t

    def avance(self, secondes):
        self.t += secondes


class RunnerSansProcessus(Runner):
    """Runner dont le processus est simule vivant : `generate` inscrit la requete sans rien lancer."""

    @property
    def alive(self):
        return True


def sans_processus(clock=None, batch=False):
    """Runner sans processus : `generate` l'inscrit en file, `_send` est remplace par un enregistreur."""
    env = {"RUNNER_BATCH": "1"} if batch else {}
    r = RunnerSansProcessus([sys.executable, "-c", "pass"], env, clock=clock or time.monotonic)
    r.state = "ready"
    r.envoyes = []
    r._send = lambda obj: r.envoyes.append(obj) or True
    return r


def recevoir(r, event):
    """Route un evenement du runner comme le fait le lecteur de stdout, sous le verrou."""
    with r._lock:
        r._dispatch(event)


def lancer(r, rid):
    r.generate({"id": rid})


def test_repos_sans_processus():
    r = sans_processus()
    assert r.activity == REPOS


def test_engine_state_repos_sans_runner():
    assert Engine(Config()).state()["activity"] == ACTIVITY_REPOS == REPOS


def test_engine_state_expose_le_runner():
    horloge = Horloge()
    engine = Engine(Config(), runner=sans_processus(clock=horloge), model_id="m")
    lancer(engine.runner, "a")
    assert engine.state()["activity"]["active"] == 1


def test_prefill_puis_decodage():
    horloge = Horloge()
    r = sans_processus(clock=horloge)
    lancer(r, "a")
    recevoir(r, {"event": "progress", "id": "a", "phase": "prefill", "processed": 1240, "total": 3000})
    assert r.activity == {
        "active": 1,
        "waiting": 0,
        "prefill": {"done": 1240, "total": 3000},
        "decode_tokens": 0,
        "tps": 0.0,
    }
    recevoir(r, {"event": "progress", "id": "a", "phase": "prefill", "processed": 3000, "total": 3000})
    assert r.activity["prefill"] == {"done": 3000, "total": 3000}
    recevoir(r, {"event": "token", "id": "a", "text": "x", "ntoks": 1})
    assert r.activity["prefill"] is None
    assert r.activity["decode_tokens"] == 1
    recevoir(r, {"event": "progress", "id": "a", "phase": "decode", "ntoks": 12, "prompt_tokens": 3000})
    assert r.activity["decode_tokens"] == 12


def test_plusieurs_requetes_en_lot_sommees():
    horloge = Horloge()
    r = sans_processus(clock=horloge, batch=True)
    lancer(r, "a")
    lancer(r, "b")
    lancer(r, "c")
    recevoir(r, {"event": "progress", "id": "a", "phase": "prefill", "processed": 1000, "total": 2000})
    recevoir(r, {"event": "progress", "id": "b", "phase": "prefill", "processed": 500, "total": 1000})
    recevoir(r, {"event": "token", "id": "c", "text": "x", "ntoks": 7})
    act = r.activity
    assert act["active"] == 3 and act["waiting"] == 0
    assert act["prefill"] == {"done": 1500, "total": 3000}
    assert act["decode_tokens"] == 7


def test_file_comptee_sans_etre_active():
    r = sans_processus()
    lancer(r, "a")
    lancer(r, "b")
    act = r.activity
    assert (act["active"], act["waiting"]) == (1, 1)
    assert act["decode_tokens"] == 0


def test_token_sans_ntoks_ne_bouge_pas_le_compteur():
    horloge = Horloge()
    r = sans_processus(clock=horloge)
    lancer(r, "a")
    recevoir(r, {"event": "token", "id": "a", "text": "ancien runner"})
    assert r.activity["decode_tokens"] == 0
    assert r.activity["tps"] == 0.0


def test_remise_a_zero_apres_done():
    horloge = Horloge()
    r = sans_processus(clock=horloge)
    lancer(r, "a")
    recevoir(r, {"event": "token", "id": "a", "text": "x", "ntoks": 5})
    horloge.avance(0.5)
    recevoir(r, {"event": "done", "id": "a", "finish_reason": "stop", "ntoks": 5, "tps": 9.0})
    assert r.activity == REPOS


def test_remise_a_zero_apres_mort_du_runner():
    horloge = Horloge()
    r = sans_processus(clock=horloge)
    lancer(r, "a")
    lancer(r, "b")
    recevoir(r, {"event": "token", "id": "a", "text": "x", "ntoks": 5})
    with r._lock:
        r._fail_all("runner died")
    assert r.activity == REPOS


def test_debit_fenetre_glissante():
    horloge = Horloge(0.0)
    assert FENETRE_DEBIT_S == 2.0
    r = sans_processus(clock=horloge)
    lancer(r, "a")
    recevoir(r, {"event": "token", "id": "a", "text": "x", "ntoks": 10})  # t=0 : premier jeton
    horloge.avance(1.0)
    recevoir(r, {"event": "token", "id": "a", "text": "x", "ntoks": 30})  # t=1 : +20
    horloge.avance(0.5)
    assert r.activity["tps"] == 20.0  # 30 jetons sur 1,5 s : la periode est plus courte que la fenetre
    horloge.avance(1.0)  # t=2.5 : l'ajout de t=0 sort de la fenetre
    assert r.activity["tps"] == 10.0  # 20 jetons sur 2 s
    horloge.avance(1.0)  # t=3.5 : plus rien dans la fenetre
    assert r.activity["tps"] == 0.0
    assert r.activity["decode_tokens"] == 30


def test_debit_null_quand_rien_n_est_actif():
    horloge = Horloge()
    r = sans_processus(clock=horloge)
    assert r.activity["tps"] is None
    lancer(r, "a")
    recevoir(r, {"event": "token", "id": "a", "text": "x", "ntoks": 4})
    horloge.avance(0.5)
    assert r.activity["tps"] == 8.0
    recevoir(r, {"event": "done", "id": "a", "finish_reason": "stop", "ntoks": 4})
    assert r.activity["tps"] is None


def test_requete_en_file_ne_compte_pas_ses_jetons():
    horloge = Horloge()
    r = sans_processus(clock=horloge)
    lancer(r, "a")
    lancer(r, "b")
    recevoir(r, {"event": "token", "id": "b", "text": "x", "ntoks": 3})
    assert r.activity["decode_tokens"] == 0


@pytest.fixture
def runners():
    made = []

    def make(batch=False):
        env = {"MLX_WORLD_SIZE": "1", "RUNNER_BATCH": "1" if batch else "0"}
        runner = Runner([sys.executable, str(FAKE), "gen"], env)
        made.append(runner)
        return runner

    yield make
    for runner in made:
        runner.stop(grace_s=2)


def test_runner_reel_fake_compte_puis_remet_a_zero(runners):
    r = runners()
    r.start(timeout_s=10)
    box = []
    thread = threading.Thread(
        target=lambda: box.extend(r.generate({"id": "a", "n_tokens": 4, "prefill": 2, "delay": 0.05})),
        daemon=True,
    )
    thread.start()
    thread.join(5)
    assert not thread.is_alive()
    assert box[-1]["event"] == "done"
    assert r.activity == REPOS


def test_runner_reel_fake_pendant_la_requete(runners):
    r = runners()
    r.start(timeout_s=10)
    file: queue.Queue = queue.Queue()
    thread = threading.Thread(
        target=lambda: [file.put(e) for e in r.generate({"id": "a", "n_tokens": 6, "delay": 0.2})],
        daemon=True,
    )
    thread.start()
    deadline = time.monotonic() + 5
    vu = None
    while time.monotonic() < deadline:
        act = r.activity
        if act["decode_tokens"] >= 1:
            vu = act
            break
        time.sleep(0.01)
    thread.join(10)
    assert vu is not None and vu["active"] == 1 and vu["tps"] is not None
    assert r.activity == REPOS


def test_runner_reel_fake_mort_remet_a_zero(runners):
    r = runners()
    r.start(timeout_s=10)
    events = list(r.generate({"id": "a", "n_tokens": 5, "delay": 0.05, "die_after": 1}))
    assert events[-1]["event"] == "error"
    time.sleep(0.2)
    assert r.activity == REPOS
