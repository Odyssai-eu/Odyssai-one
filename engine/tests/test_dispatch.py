"""Repartition de l'inference (master en mode replica) : unitaires `Dispatcher`, puis bout en bout.

Unitaires : horloge injectee, listes de replicas fabriquees. Bout en bout : un master et deux replicas
(Alpha, Beta) sur 127.0.0.1, faux runner partout. Attentes par boucles bornees ; chaque requete HTTP de test a
un delai de 10 s. Aucun test ne contacte Internet. Chaque test arrete ses runners et ses serveurs.
"""

import http.client
import json
import socket
import struct
import sys
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from one import dispatch
from one.cluster_auth import sign
from one.discovery import cluster_tag
from one.dispatch import LOCAL, Dispatcher, session_of
from one.supervisor import Runner

HERE = Path(__file__).resolve().parent
FAKE_RUNNER = HERE / "fake_runner.py"
TIMEOUT = 10
LOOP_S = 10
CANCEL_S = 5
SECRET = "b2" * 32
TAG = cluster_tag(SECRET)
KEY = "k" * 20
MODEL = "acme/Dispatch"
MODEL_FILES = {
    "config.json": b'{"model_type": "demo"}',
    "model.safetensors": bytes(range(256)) * 4,
    "mode.txt": b"gen",
}
MESSAGES = [{"role": "user", "content": "salut"}]
SSE_DONE = b"data: [DONE]"


# --- unitaires : Dispatcher ------------------------------------------------------------------------


class Clock:
    def __init__(self, start: float = 0.0):
        self.t = start

    def __call__(self) -> float:
        return self.t


def view(name: str, *, status: str = "ok", phase: str = "ready", queue: int = 0, slots=None) -> dict:
    found = {"name": name, "host": "127.0.0.1", "port": 1, "status": status, "phase": phase, "queue": queue}
    if slots is not None:
        found["slots"] = slots
    return found


def make(
    replicas=(), local: bool = True, clock: Clock | None = None, ttl: float = 1800, local_slots: int = 1
):
    """Dispatcher sur des replicas, un drapeau `local` et des places locales modifiables (`state`)."""
    clock = clock or Clock()
    state = {"replicas": list(replicas), "local": local, "local_slots": local_slots}
    dispatcher = Dispatcher(
        lambda: state["replicas"],
        lambda: state["local"],
        affinity_ttl_s=ttl,
        now=clock,
        local_slots=lambda: state["local_slots"],
    )
    return dispatcher, state, clock


def test_only_a_ready_local_runner_gives_local():
    dispatcher, _, _ = make()
    assert dispatcher.pick(None) == LOCAL


def test_a_ready_replica_serves_when_local_is_not_ready():
    dispatcher, _, _ = make([view("A")], local=False)
    assert dispatcher.pick(None) == "A"


def test_nothing_ready_gives_none():
    dispatcher, _, _ = make([], local=False)
    assert dispatcher.pick(None) is None
    assert dispatcher.claim(None) is None


@pytest.mark.parametrize(
    "bad",
    [
        {"status": "unreachable"},
        {"status": "pending"},
        {"phase": "syncing"},
        {"phase": "loading"},
        {"phase": "error"},
        {"phase": "idle"},
    ],
)
def test_a_replica_that_is_not_ready_is_never_chosen(bad):
    dispatcher, _, _ = make([view("A", **bad), view("B")], local=False)
    chosen = {dispatcher.pick(None) for _ in range(5)}
    assert chosen == {"B"}


def test_a_begun_request_sends_the_next_one_to_the_replica():
    dispatcher, _, _ = make([view("A")])
    assert dispatcher.pick(None) == LOCAL  # egalite : le local d'abord
    dispatcher.begin(LOCAL)
    assert dispatcher.pick(None) == "A"


def test_on_a_tie_local_then_alphabetical_order():
    dispatcher, _, _ = make([view("B"), view("A")])
    assert dispatcher.pick(None) == LOCAL
    dispatcher, _, _ = make([view("B"), view("A")], local=False)
    assert dispatcher.pick(None) == "A"


def test_the_probed_queue_counts_as_load():
    dispatcher, _, _ = make([view("A", queue=3), view("B", queue=1)], local=False)
    assert dispatcher.pick(None) == "B"
    dispatcher, _, _ = make([view("A", queue=3), view("B", queue=1)])
    assert dispatcher.pick(None) == LOCAL  # 0 < 1
    dispatcher.begin(LOCAL)
    dispatcher.begin(LOCAL)
    assert dispatcher.pick(None) == "B"  # LOCAL 2, B 1, A 3


def test_end_releases_the_load():
    dispatcher, _, _ = make([view("A")])
    dispatcher.begin(LOCAL)
    assert dispatcher.pick(None) == "A"
    dispatcher.end(LOCAL, ok=True)
    assert dispatcher.pick(None) == LOCAL


def test_claim_counts_the_choice_at_once():
    dispatcher, _, _ = make([view("A")])
    assert dispatcher.claim(None) == LOCAL
    assert dispatcher.claim(None) == "A"
    assert dispatcher.claim(None) == LOCAL  # 1 et 1 : egalite, le local d'abord
    # `pick` ne compte rien : deux appels rendent la meme cible.
    dispatcher, _, _ = make([view("A")])
    assert dispatcher.pick(None) == dispatcher.pick(None) == LOCAL


def test_affinity_keeps_a_session_on_its_target_while_it_has_a_free_slot():
    dispatcher, _, _ = make([view("A")], local_slots=4)
    assert dispatcher.pick("s") == LOCAL
    dispatcher.begin(LOCAL)
    dispatcher.begin(LOCAL)
    assert dispatcher.pick("s") == LOCAL  # 2 places sur 4 prises : la session reste, cache garde
    assert dispatcher.pick(None) == "A"


def test_a_full_target_sends_its_session_to_a_free_one_and_the_session_follows():
    # Cas mesure le 2026-12-20 : un replica a une place occupe par une longue generation, la meme
    # session revient (client qui abandonne apres 600 s et rejoue) ; elle ne doit pas faire la queue.
    dispatcher, _, _ = make([view("A", slots=1), view("B", slots=1)], local=False)
    assert dispatcher.claim("s") == "A"
    assert dispatcher.claim("s") == "B"  # A pleine : la requete part sur B
    dispatcher.end("B", True)
    assert dispatcher.pick("s") == "B"  # A toujours pleine, la session est restee attachee a B


def test_a_replica_without_announced_slots_counts_one():
    dispatcher, _, _ = make([view("A"), view("B")], local=False)
    assert dispatcher.claim("s") == "A"
    assert dispatcher.claim("s") == "B"


def test_the_probed_queue_makes_a_replica_full():
    dispatcher, state, _ = make([view("A", slots=2), view("B", slots=2)], local=False)
    assert dispatcher.pick("s") == "A"
    state["replicas"] = [view("A", slots=2, queue=2), view("B", slots=2)]
    assert dispatcher.pick("s") == "B"


def test_affinity_moves_when_its_target_is_no_longer_ready():
    dispatcher, state, _ = make([view("A")])
    assert dispatcher.pick("s") == LOCAL
    state["local"] = False
    assert dispatcher.pick("s") == "A"
    state["local"] = True
    assert dispatcher.pick("s") == "A"  # l'affinite a suivi la nouvelle cible


def test_affinity_expires_exactly_after_the_ttl_without_request():
    clock = Clock()
    dispatcher, _, _ = make([view("A")], clock=clock, local_slots=2)
    assert dispatcher.pick("s") == LOCAL
    dispatcher.begin(LOCAL)
    clock.t = 1799.0
    assert dispatcher.pick("s") == LOCAL  # encore tenue
    clock.t = 1799.0 + 1800.0
    assert dispatcher.pick("s") == "A"  # 1 800 s apres la derniere requete : expiree


def test_affinity_expires_at_exactly_one_ttl_without_request():
    clock = Clock()
    dispatcher, _, _ = make([view("A")], clock=clock, local_slots=2)
    assert dispatcher.pick("s") == LOCAL
    dispatcher.begin(LOCAL)
    clock.t = 1800.0
    assert dispatcher.pick("s") == "A"


def test_affinity_refresh_is_sliding():
    clock = Clock()
    dispatcher, _, _ = make([view("A")], clock=clock, local_slots=2)
    assert dispatcher.pick("s") == LOCAL
    dispatcher.begin(LOCAL)
    clock.t = 1000.0
    assert dispatcher.pick("s") == LOCAL  # rafraichie jusqu'a 2800
    clock.t = 2700.0
    assert dispatcher.pick("s") == LOCAL  # encore tenue (2700 < 2800), rafraichie jusqu'a 4500
    clock.t = 4499.0
    assert dispatcher.pick("s") == LOCAL
    clock.t = 6300.0
    assert dispatcher.pick("s") == "A"


def test_exclude_beats_affinity():
    dispatcher, _, _ = make([view("A")])
    assert dispatcher.pick("s") == LOCAL
    assert dispatcher.pick("s", frozenset({LOCAL})) == "A"


def test_forget_drops_the_affinities_pointing_to_a_target():
    dispatcher, _, _ = make([view("A")])
    assert dispatcher.pick("s") == LOCAL
    dispatcher.forget(LOCAL)
    dispatcher.begin(LOCAL)
    assert dispatcher.pick("s") == "A"


def test_at_most_ten_thousand_sessions_and_the_oldest_is_evicted():
    dispatcher, _, _ = make([view("A")], local_slots=2)
    for index in range(10_001):
        assert dispatcher.pick(f"s{index}") == LOCAL
    dispatcher.begin(LOCAL)
    assert dispatcher.pick("s10000") == LOCAL  # la plus recente est gardee
    assert dispatcher.pick("s0") == "A"  # la plus ancienne a ete evincee : choix neuf


def test_targets_report_load_and_served_counts():
    dispatcher, _, _ = make([view("A", queue=2)])
    dispatcher.begin(LOCAL)
    dispatcher.end(LOCAL, ok=True)
    assert dispatcher.targets() == [
        {"name": LOCAL, "queue": 0, "served": 1},
        {"name": "A", "queue": 2, "served": 0},
    ]
    dispatcher.begin("A")
    assert dispatcher.targets()[1] == {"name": "A", "queue": 3, "served": 0}


def test_a_failed_request_is_not_counted_as_served():
    dispatcher, _, _ = make([view("A")], local=False)
    dispatcher.begin("A")
    dispatcher.end("A", ok=False)
    assert dispatcher.targets() == [{"name": "A", "queue": 0, "served": 0}]


def test_a_replica_that_served_stays_listed_once_no_longer_ready():
    dispatcher, state, _ = make([view("A")], local=False)
    dispatcher.begin("A")
    dispatcher.end("A", ok=True)
    state["replicas"] = [view("A", status="unreachable")]
    assert dispatcher.targets() == [{"name": "A", "queue": 0, "served": 1}]


def test_a_target_never_ready_is_not_listed():
    dispatcher, _, _ = make([view("A", phase="syncing")], local=False)
    assert dispatcher.targets() == []


def test_session_of_reads_the_body_then_the_header():
    assert session_of({"session_id": "s"}, {"X-Session-Id": "h"}) == "s"
    assert session_of({}, {"X-Session-Id": "h"}) == "h"
    assert session_of({"session_id": ""}, {"X-Session-Id": "h"}) == "h"
    assert session_of({"session_id": 3}, {"X-Session-Id": "h"}) == "h"
    assert session_of({"session_id": "   "}, {}) is None
    assert session_of(None, {"X-Session-Id": "   "}) is None
    assert session_of(None, {}) is None
    assert session_of({"messages": []}, None) is None


# --- relais : issues directes, sans cluster -----------------------------------------------------


@contextmanager
def stub_replica(status: int):
    """Faux replica : repond `status` a toute requete POST, en JSON `{}`. Rend son adresse."""

    class Stub(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (nom impose par http.server)
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", "2")
            self.end_headers()
            self.wfile.write(b"{}")

        def log_message(self, format, *args):  # noqa: A002
            """Silence."""

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    thread.start()
    try:
        yield {"host": "127.0.0.1", "port": server.server_address[1]}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(TIMEOUT)


def relay_once(peer: dict):
    """Relais d'une requete vide vers `peer`. Rend (issue, en-tetes ecrits, blocs ecrits)."""
    heads, chunks = [], []
    outcome = dispatch.relay(
        peer,
        SECRET,
        "/v1/messages",
        b"{}",
        {"Content-Type": "application/json"},
        lambda status, headers: heads.append((status, headers)),
        chunks.append,
        TIMEOUT,
    )
    return outcome, heads, chunks


def test_relay_retries_a_503_without_writing_anything():
    with stub_replica(503) as peer:
        outcome, heads, chunks = relay_once(peer)
    assert (outcome, heads, chunks) == ("retry", [], [])


def test_relay_copies_a_500_as_it_is_without_retry():
    with stub_replica(500) as peer:
        outcome, heads, chunks = relay_once(peer)
    assert outcome == "done"
    assert [status for status, _ in heads] == [500]
    assert ("Connection", "close") in heads[0][1]
    assert b"".join(chunks) == b"{}"


def test_relay_retries_a_refused_connection():
    probe = socket.create_server(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    outcome, heads, chunks = relay_once({"host": "127.0.0.1", "port": port})
    assert (outcome, heads, chunks) == ("retry", [], [])


# --- bout en bout : master et deux replicas ------------------------------------------------------


def put_model(models_dir: Path, files: dict[str, bytes]) -> Path:
    folder = models_dir / MODEL
    for rel, data in files.items():
        target = folder / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    return folder


def fake_runner_factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE_RUNNER), mode], {"MLX_WORLD_SIZE": "1"})


def chat_body(messages=None, **extra) -> dict:
    return {"model": "nom-quelconque", "messages": messages or MESSAGES, **extra}


def slow(nonce: int, n: int = 30, delay: float = 0.05) -> str:
    """Consigne pour le faux runner : `n` tokens espaces de `delay`. `nonce` rend chaque session unique."""
    return "test:" + json.dumps({"n_tokens": n, "delay": delay, "nonce": nonce})


def call(base: str, path: str, payload=None, *, method: str = "POST", secret: str | None = None):
    """Requete HTTP reelle. Rend (statut, corps brut). `secret` : la requete est signee comme un replica."""
    parts = urlsplit(base)
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if body is not None else {}
    if secret is not None:
        timestamp = int(time.time())
        headers["X-One-Timestamp"] = str(timestamp)
        headers["X-One-Signature"] = sign(secret, method, path, body or b"", timestamp)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        conn.request(method, path, body=body, headers=headers)
        resp = conn.getresponse()
        return resp.status, resp.read()
    finally:
        conn.close()


def call_json(base: str, path: str, payload=None, **kwargs) -> tuple[int, dict]:
    status, raw = call(base, path, payload, **kwargs)
    return status, json.loads(raw.decode("utf-8"))


def wait_until(predicate, what: str, limit: float = LOOP_S) -> None:
    deadline = time.monotonic() + limit
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError(f"{what} non atteint en {limit} s")


def runner_events(engine) -> list[dict]:
    runner = engine.runner
    return [] if runner is None else runner.events


def gens(engine) -> list[str]:
    """Identifiants des requetes `gen` recues par le faux runner de `engine`."""
    return [e["id"] for e in runner_events(engine) if e.get("event") == "got" and e.get("cmd") == "gen"]


def without_ids(payload: dict) -> dict:
    return {key: value for key, value in payload.items() if key not in ("id", "created")}


def entry(name: str, port: int) -> dict:
    return {"name": name, "host": "127.0.0.1", "port": port, "txt": {"role": "replica", "cluster": TAG}}


@dataclass
class Cluster:
    master: object
    mbase: str
    replicas: dict  # nom -> (engine, base)
    peers: list = field(default_factory=list)  # pairs Bonjour fabriques : le master lit cette liste
    stop: object = None  # arret d'un serveur de replica en cours de test (fixture `node`)

    def base(self, name: str) -> str:
        return self.replicas[name][1]

    def engine(self, name: str):
        return self.replicas[name][0]

    def gen_counts(self) -> dict[str, int]:
        counts = {LOCAL: len(gens(self.master))}
        for name, (engine, _) in self.replicas.items():
            counts[name] = len(gens(engine))
        return counts

    def served_by(self, rid: str) -> list[str]:
        found = [LOCAL] if rid in gens(self.master) else []
        found += [name for name, (engine, _) in self.replicas.items() if rid in gens(engine)]
        return found

    def replica_names(self) -> list[str]:
        return list(self.replicas)

    def set_port(self, name: str, port: int) -> None:
        for pair in self.peers:
            if pair["name"] == name:
                pair["port"] = port


@pytest.fixture
def cluster(node):
    """Un master et deux replicas (Alpha, Beta) appaires, en mode replica ; le registre du master les voit."""
    master, mbase = node("master", role="master", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    alpha, abase = node("Alpha", role="replica", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    beta, bbase = node("Beta", role="replica", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    for engine in (master, alpha, beta):
        engine.config.mode = "replica"
    master.fleet.sync_poll_s = 0.02
    peers = [entry("Alpha", urlsplit(abase).port), entry("Beta", urlsplit(bbase).port)]
    master.peers = lambda: peers
    made = Cluster(master, mbase, {"Alpha": (alpha, abase), "Beta": (beta, bbase)}, peers, node.stop)
    yield made
    for engine in (master, alpha, beta):
        engine.shutdown()


def replicas_ready(c: Cluster) -> bool:
    c.master.replicas.poll_once()
    views = c.master.replicas.list()
    return len(views) == 2 and all(v["status"] == "ok" and v["phase"] == "ready" for v in views)


def bring_up(c: Cluster) -> None:
    """Charge MODEL sur le master ; le modele part vers les deux replicas, qui sont prets."""
    put_model(c.master.config.models_dir, MODEL_FILES)
    status, body = call_json(c.mbase, "/admin/load", {"model": MODEL})
    assert status == 202, body
    wait_until(lambda: c.master.loaded(), "master charge")
    wait_until(lambda: replicas_ready(c), "replicas prets")


@contextmanager
def local_busy(master):
    """Le runner du master est occupe : les requetes suivantes vont aux replicas (Alpha d'abord)."""
    master.dispatcher.begin(LOCAL)
    try:
        yield
    finally:
        master.dispatcher.end(LOCAL, ok=False)


def open_stream(base: str, payload: dict):
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    return conn, conn.getresponse()


def read_frames(resp, limit: int | None = None) -> list[bytes]:
    """Lignes `data:` jusqu'a la fermeture, ou `limit` lignes. Une coupure en cours de flux est tolere."""
    lines: list[bytes] = []
    try:
        while limit is None or len(lines) < limit:
            line = resp.readline()
            if not line:
                break
            if line.startswith(b"data: "):
                lines.append(line.rstrip(b"\r\n"))
    except (OSError, http.client.HTTPException):
        pass
    return lines


def test_three_long_requests_at_once_do_not_all_land_on_one_target(cluster):
    bring_up(cluster)
    results: dict[int, tuple[int, dict]] = {}

    def run(index: int) -> None:
        results[index] = call_json(cluster.mbase, "/v1/chat/completions", chat_body(session_id=slow(index)))

    threads = [threading.Thread(target=run, args=(index,)) for index in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(TIMEOUT * 3)
    served = []
    for index in range(3):
        status, payload = results[index]
        assert status == 200, payload
        where = cluster.served_by(payload["id"])
        assert len(where) == 1, where
        served.append(where[0])
    assert len(set(served)) == 3, served
    _, state = call_json(cluster.mbase, "/admin/state", method="GET")
    by_name = {item["name"]: item["served"] for item in state["targets"]}
    assert by_name == {
        LOCAL: served.count(LOCAL),
        "Alpha": served.count("Alpha"),
        "Beta": served.count("Beta"),
    }


ZERO = {"in": 0, "out": 0}


def test_master_status_relays_the_tokens_of_each_replica(cluster):
    """Un tableau de bord lit les jetons des replicas sur le master : il n'a pas leur cle."""
    bring_up(cluster)
    status, _ = call_json(cluster.base("Alpha"), "/v1/chat/completions", chat_body())
    assert status == 200
    cluster.master.replicas.poll_once()
    relayed = {r["name"]: r["tokens"] for r in cluster.master.status()["replicas"]}
    counted = cluster.replicas["Alpha"][0].tokens.state()
    assert counted["odo"]["in"] > 0 and counted["odo"]["out"] > 0
    assert relayed == {"Alpha": counted, "Beta": {"since_load": ZERO, "odo": ZERO}}
    # Un replica que le master ne peut pas servir pour l'instant garde sa ligne : son total ne disparait pas.
    cluster.master.replicas.set_phase("Beta", "error", error="busy")
    assert [r["name"] for r in cluster.master.status()["replicas"]] == ["Alpha", "Beta"]


def test_a_relayed_reply_is_the_same_as_a_direct_call(cluster):
    bring_up(cluster)
    with local_busy(cluster.master):
        status, relayed = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
    status_direct, direct = call_json(cluster.base("Alpha"), "/v1/chat/completions", chat_body())
    assert status == status_direct == 200
    assert without_ids(relayed) == without_ids(direct)
    assert cluster.served_by(relayed["id"]) == ["Alpha"]


def test_messages_are_relayed_too(cluster):
    bring_up(cluster)
    body = {"model": "x", "max_tokens": 16, "messages": MESSAGES}
    before = cluster.gen_counts()
    with local_busy(cluster.master):
        status, relayed = call_json(cluster.mbase, "/v1/messages", body)
    status_direct, direct = call_json(cluster.base("Alpha"), "/v1/messages", body)
    assert status == status_direct == 200
    assert {k: v for k, v in relayed.items() if k != "id"} == {k: v for k, v in direct.items() if k != "id"}
    after = cluster.gen_counts()
    # Une requete relayee, puis l'appel direct : deux generations sur Alpha, rien ailleurs.
    assert after == {**before, "Alpha": before["Alpha"] + 2}


def test_a_stream_is_relayed_without_buffering(cluster):
    bring_up(cluster)
    payload = chat_body(stream=True, session_id=slow(0, n=10, delay=0.3))
    with local_busy(cluster.master):
        started = time.monotonic()
        conn, resp = open_stream(cluster.mbase, payload)
        try:
            first = done = None
            while True:
                line = resp.readline()
                if not line:
                    break
                if line.startswith(b"data: "):
                    now = time.monotonic()
                    if first is None:
                        first = now
                    if line.rstrip(b"\r\n") == SSE_DONE:
                        done = now
        finally:
            conn.close()
    assert resp.status == 200
    assert done is not None, "le flux ne se termine pas par [DONE]"
    assert first < (started + done) / 2, (first - started, done - started)


def test_a_stream_is_relayed_in_full_with_done(cluster):
    bring_up(cluster)
    payload = chat_body(stream=True, session_id=slow(1, n=4, delay=0.01))
    with local_busy(cluster.master):
        conn, resp = open_stream(cluster.mbase, payload)
        try:
            frames = read_frames(resp)
        finally:
            conn.close()
    assert frames[-1] == SSE_DONE
    assert resp.status == 200


def post_headers(base: str, session: str) -> dict:
    """Requete avec la session dans l'en-tete `X-Session-Id` seulement (le corps n'en porte pas)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        conn.request(
            "POST",
            "/v1/chat/completions",
            body=json.dumps(chat_body()).encode("utf-8"),
            headers={"Content-Type": "application/json", "X-Session-Id": session},
        )
        resp = conn.getresponse()
        assert resp.status == 200
        return json.loads(resp.read())
    finally:
        conn.close()


def test_the_same_session_goes_back_to_the_same_target_body_and_header(cluster):
    bring_up(cluster)
    # Premiere requete : le local est occupe, la session va a Alpha. Ensuite le local est libre : sans
    # affinite, la session retournerait au local (egalite, local d'abord).
    with local_busy(cluster.master):
        status, first = call_json(cluster.mbase, "/v1/chat/completions", chat_body(session_id="session-A"))
    assert status == 200
    status, second = call_json(cluster.mbase, "/v1/chat/completions", chat_body(session_id="session-A"))
    assert status == 200
    assert cluster.served_by(first["id"]) == cluster.served_by(second["id"]) == ["Alpha"]

    with local_busy(cluster.master):
        headed = post_headers(cluster.mbase, "session-H")
    again = post_headers(cluster.mbase, "session-H")
    assert cluster.served_by(headed["id"]) == cluster.served_by(again["id"]) == ["Alpha"]


def test_a_replica_that_is_down_is_retried_once_on_another_target(cluster):
    bring_up(cluster)
    # Le local ne sert pas. Alpha (premier par ordre alphabetique) est arrete, mais le registre, lui, ne
    # l'a pas vu : la premiere tentative echoue avant le premier octet, la seconde va a Beta.
    cluster.master.loaded = lambda: False
    cluster.stop(cluster.base("Alpha"))
    status, payload = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
    assert status == 200, payload
    assert cluster.served_by(payload["id"]) == ["Beta"]


def test_a_replica_whose_splash_died_gets_no_more_requests(cluster, fake_splash):
    alpha = cluster.engine("Alpha")
    alpha.runner_factory = fake_splash.runner
    bring_up(cluster)
    with local_busy(cluster.master):  # Alpha passe avant Beta : c'est Splash qui repond
        status, payload = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
        assert status == 200, payload
        assert payload["choices"][0]["message"]["content"] == "salut"

        fake_splash.kill()
        wait_until(lambda: alpha.state()["runner"] == "error", "mort de Splash vue par Alpha")
        # Le master n'a pas encore sonde Alpha : sa reponse 503 envoie la requete a Beta, sans erreur client.
        status, payload = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
        assert status == 200, payload
        assert cluster.served_by(payload["id"]) == ["Beta"]

        # Un sondage suffit : Alpha n'est plus une cible.
        cluster.master.replicas.poll_once()
        view = cluster.master.replicas.get("Alpha")
        assert (view["runner"], view["phase"]) == ("error", "idle")
        dispatcher = cluster.master.dispatcher
        assert dispatcher.pick(None, frozenset({LOCAL, "Beta"})) is None
        assert dispatcher.pick(None) == "Beta"

    # Le mecanisme existant de la flotte recharge ensuite le modele sur Alpha, qui redevient une cible.
    wait_until(lambda: replicas_ready(cluster), "Alpha recharge")
    assert cluster.master.dispatcher.pick(None, frozenset({LOCAL, "Beta"})) == "Alpha"


def test_with_both_replicas_down_and_no_local_model_the_answer_is_503(cluster):
    bring_up(cluster)
    cluster.master.loaded = lambda: False
    cluster.stop(cluster.base("Alpha"))
    cluster.stop(cluster.base("Beta"))
    status, payload = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
    assert status == 503
    assert payload["error"]["type"] == "no_model_loaded"
    assert "injoignables" in payload["error"]["message"]
    status, payload = call_json(
        cluster.mbase, "/v1/messages", {"model": "x", "max_tokens": 4, "messages": MESSAGES}
    )
    assert status == 503
    assert payload["error"]["type"] == "overloaded_error"


def test_no_retry_after_the_first_byte(cluster):
    proxy = CutProxy(cluster.engine("Alpha").listen_port)
    try:
        # Le proxy est pose avant le premier sondage : le registre y dirige le relais.
        cluster.set_port("Alpha", proxy.port)
        bring_up(cluster)
        before = cluster.gen_counts()
        with local_busy(cluster.master):
            conn, resp = open_stream(cluster.mbase, chat_body(stream=True, session_id=slow(7, n=60)))
            try:
                first = read_frames(resp, limit=1)
                assert first, "aucun fragment recu avant la coupure"
                proxy.reset_all()  # coupure apres le premier fragment : le client a deja recu des octets
                rest = read_frames(resp)
            finally:
                resp.close()
                conn.close()
        assert SSE_DONE not in first + rest
        after = cluster.gen_counts()
        assert after["Beta"] == before["Beta"], "la requete a ete rejouee sur Beta"
        assert after[LOCAL] == before[LOCAL]
    finally:
        proxy.close()


def test_a_replica_error_400_is_copied_without_retry(cluster):
    bring_up(cluster)
    before = cluster.gen_counts()
    with local_busy(cluster.master):
        status, relayed = call_json(cluster.mbase, "/v1/chat/completions", {"model": "x"})
    status_direct, direct = call_json(cluster.base("Alpha"), "/v1/chat/completions", {"model": "x"})
    assert status == status_direct == 400
    assert relayed == direct
    assert cluster.gen_counts() == before  # rien n'a ete genere, donc rien n'a ete rejoue


def test_a_client_leaving_mid_stream_cancels_on_the_replica(cluster):
    bring_up(cluster)
    with local_busy(cluster.master):
        conn, resp = open_stream(cluster.mbase, chat_body(stream=True, session_id=slow(3, n=200, delay=0.05)))
        try:
            first = read_frames(resp, limit=1)
        finally:
            resp.close()  # le makefile de la reponse garde le socket ouvert : il faut fermer les deux
            conn.close()
    assert first, "aucun fragment recu"
    rid = json.loads(first[0][len(b"data: ") :])["id"]
    engine = cluster.engine("Alpha")

    def cancelled() -> bool:
        return any(e.get("cmd") == "cancel" and e.get("id") == rid for e in runner_events(engine))

    wait_until(cancelled, "annulation sur le replica", limit=CANCEL_S)


# --- routes miroir, modes, arret -----------------------------------------------------------------


class CutProxy:
    """Relais TCP de test vers un replica. `reset_all` coupe (RST) les connexions en cours."""

    def __init__(self, upstream_port: int):
        self.upstream_port = upstream_port
        self._listener = socket.create_server(("127.0.0.1", 0))
        self._listener.settimeout(0.2)
        self.port = self._listener.getsockname()[1]
        self._closing = threading.Event()
        self._lock = threading.Lock()
        self._pairs: list[tuple[socket.socket, socket.socket]] = []
        threading.Thread(target=self._accept, daemon=True).start()

    def _accept(self) -> None:
        while not self._closing.is_set():
            try:
                inbound, _ = self._listener.accept()
            except TimeoutError:
                continue
            except OSError:
                return
            threading.Thread(target=self._pipe, args=(inbound,), daemon=True).start()

    def _pipe(self, inbound: socket.socket) -> None:
        try:
            outbound = socket.create_connection(("127.0.0.1", self.upstream_port), timeout=TIMEOUT)
        except OSError:
            inbound.close()
            return
        with self._lock:
            self._pairs.append((inbound, outbound))
        threading.Thread(target=_forward, args=(inbound, outbound), daemon=True).start()
        _forward(outbound, inbound)

    def reset_all(self) -> None:
        with self._lock:
            pairs = list(self._pairs)
            self._pairs.clear()
        for pair in pairs:
            for sock in pair:
                _reset(sock)

    def close(self) -> None:
        self._closing.set()
        self.reset_all()
        self._listener.close()


def _forward(src: socket.socket, dst: socket.socket) -> None:
    try:
        while True:
            data = src.recv(65536)
            if not data:
                break
            dst.sendall(data)
    except OSError:
        pass
    finally:
        try:
            dst.shutdown(socket.SHUT_WR)
        except OSError:
            pass


def _reset(sock: socket.socket) -> None:
    """Ferme avec RST (SO_LINGER a zero) : le pair voit une erreur de connexion, pas une fin propre."""
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.close()
    except OSError:
        pass


def test_mirror_routes_need_the_signature_and_a_replica_and_no_api_key(node):
    master, mbase = node("master", role="master", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    replica, rbase = node(
        "replica", role="replica", cluster_secret=SECRET, api_key=KEY, runner_factory=fake_runner_factory
    )
    put_model(replica.config.models_dir, MODEL_FILES)
    status, body = call_json(rbase, "/cluster/load", {"id": MODEL}, secret=SECRET)
    assert status == 202, body
    wait_until(
        lambda: call_json(rbase, "/admin/state", method="GET")[1]["runner"] == "ready", "replica charge"
    )
    body = chat_body()
    assert call(rbase, "/cluster/v1/chat/completions", body)[0] == 401
    assert call(rbase, "/cluster/v1/messages", body)[0] == 401
    status, payload = call_json(mbase, "/cluster/v1/chat/completions", body, secret=SECRET)
    assert (status, payload["error"]["type"]) == (409, "not_replica")
    status, payload = call_json(rbase, "/cluster/v1/chat/completions", body, secret=SECRET)
    assert status == 200 and payload["choices"]
    status, payload = call_json(
        rbase, "/cluster/v1/messages", {"model": "x", "max_tokens": 4, "messages": MESSAGES}, secret=SECRET
    )
    assert status == 200 and payload["type"] == "message"
    # La route publique du replica garde sa cle d'API.
    assert call(rbase, "/v1/chat/completions", body)[0] == 401


def test_mirror_chat_accepts_a_body_over_one_megabyte_but_other_cluster_routes_do_not(node):
    master, mbase = node("master", role="master", cluster_secret=SECRET, runner_factory=fake_runner_factory)
    replica, rbase = node(
        "replica", role="replica", cluster_secret=SECRET, runner_factory=fake_runner_factory
    )
    put_model(replica.config.models_dir, MODEL_FILES)
    assert call_json(rbase, "/cluster/load", {"id": MODEL}, secret=SECRET)[0] == 202
    wait_until(
        lambda: call_json(rbase, "/admin/state", method="GET")[1]["runner"] == "ready", "replica charge"
    )
    big = chat_body(messages=[{"role": "user", "content": "a" * (2 * 1024 * 1024)}])
    status, payload = call_json(rbase, "/cluster/v1/chat/completions", big, secret=SECRET)
    assert status == 200, payload
    status, _ = call(rbase, "/cluster/ping", big, secret=SECRET)
    assert status == 413


def test_normal_mode_serves_locally_and_dispatches_nothing(cluster):
    bring_up(cluster)
    cluster.master.config.mode = "normal"
    before = cluster.gen_counts()
    status, payload = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
    assert status == 200, payload
    after = cluster.gen_counts()
    assert after == {**before, LOCAL: before[LOCAL] + 1}
    _, state = call_json(cluster.mbase, "/admin/state", method="GET")
    assert state["targets"] == []


def test_a_replica_serves_locally_and_lists_no_targets(cluster):
    bring_up(cluster)
    before = cluster.gen_counts()
    status, payload = call_json(cluster.base("Alpha"), "/v1/chat/completions", chat_body())
    assert status == 200, payload
    after = cluster.gen_counts()
    assert after["Alpha"] == before["Alpha"] + 1 and after["Beta"] == before["Beta"]
    _, state = call_json(cluster.base("Alpha"), "/admin/state", method="GET")
    assert state["targets"] == []


def test_admin_stop_on_the_master_refuses_even_with_ready_replicas(cluster):
    bring_up(cluster)
    assert call_json(cluster.mbase, "/admin/stop")[0] == 200
    before = cluster.gen_counts()
    status, payload = call_json(cluster.mbase, "/v1/chat/completions", chat_body())
    assert (status, payload["error"]["type"]) == (503, "server_stopped")
    assert cluster.gen_counts() == before
    assert (
        call(cluster.mbase, "/v1/messages", {"model": "x", "max_tokens": 4, "messages": MESSAGES})[0] == 503
    )
    assert call_json(cluster.mbase, "/admin/start")[0] == 200
