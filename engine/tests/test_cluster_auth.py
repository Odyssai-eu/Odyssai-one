"""Appairage Diffie-Hellman et signature des appels de grappe.

Unitaires sur `one.cluster_auth`, puis bout en bout avec DEUX serveurs reels sur 127.0.0.1 (un master, un
replica). Aucun test ne contacte Internet. Timeout de 5 s sur chaque requete HTTP.
"""

import http.client
import io
import json
import threading
import time
import urllib.request
from urllib.parse import urlsplit

import one.server as server
import pytest
from one import VERSION, discovery
from one.app import Engine
from one.cluster_auth import (
    CODE_TTL_S,
    MAX_FAILURES,
    P,
    Pairing,
    dh_keypair,
    dh_shared,
    new_secret,
    proof,
    seal,
    session_key,
    sign,
    signed_request,
    unseal,
    verify,
)
from one.config import Config
from one.config import load as load_config
from one.server import make_server

TIMEOUT = 5
NOW = 1_800_000_000.0
SECRET_A = "a1" * 32
SECRET_B = "b2" * 32
KEY = "cle-de-test-0123456789"


class Clock:
    def __init__(self, start: float = NOW):
        self.t = start

    def __call__(self) -> float:
        return self.t


def wrong_code(code: str) -> str:
    return "1" * 8 if code == "0" * 8 else "0" * 8


# --- Pairing -----------------------------------------------------------------------------------------


def test_code_is_eight_digits():
    code = Pairing(Clock()).new_code()
    assert len(code) == 8 and code.isdigit()


def test_right_code_is_accepted_while_valid():
    clock = Clock()
    pairing = Pairing(clock)
    code = pairing.new_code()
    assert pairing.active
    assert pairing.check(code) is True


def test_code_expires_after_600_seconds():
    clock = Clock()
    pairing = Pairing(clock)
    code = pairing.new_code()
    clock.t += CODE_TTL_S - 1
    assert pairing.check(code) is True
    clock.t += 1
    assert pairing.check(code) is False
    assert pairing.active is False
    assert pairing.expires_at is None


def test_consumed_code_is_refused():
    pairing = Pairing(Clock())
    code = pairing.new_code()
    pairing.consume()
    assert pairing.check(code) is False
    assert pairing.active_code() is None


def test_five_failures_invalidate_even_the_right_code():
    pairing = Pairing(Clock())
    code = pairing.new_code()
    for _ in range(MAX_FAILURES):
        assert pairing.check(wrong_code(code)) is False
    assert pairing.check(code) is False
    assert pairing.active is False


def test_four_failures_then_the_right_code_is_accepted():
    pairing = Pairing(Clock())
    code = pairing.new_code()
    for _ in range(MAX_FAILURES - 1):
        assert pairing.check(wrong_code(code)) is False
    assert pairing.check(code) is True


def test_new_code_replaces_the_previous_code():
    pairing = Pairing(Clock())
    first = pairing.new_code()
    second = pairing.new_code()
    if first != second:
        assert pairing.check(first) is False
    assert pairing.check(second) is True


def test_new_code_resets_the_failure_counter():
    pairing = Pairing(Clock())
    first = pairing.new_code()
    for _ in range(MAX_FAILURES - 1):
        pairing.check(wrong_code(first))
    second = pairing.new_code()
    for _ in range(MAX_FAILURES - 1):
        assert pairing.check(wrong_code(second)) is False
    assert pairing.check(second) is True


def test_record_failure_counts_against_the_active_code():
    pairing = Pairing(Clock())
    pairing.new_code()
    for _ in range(MAX_FAILURES):
        pairing.record_failure()
    assert pairing.active is False


# --- Diffie-Hellman ----------------------------------------------------------------------------------


def test_group_14_constants():
    assert P.bit_length() == 2048
    hex_text = format(P, "X")
    assert hex_text.startswith("FFFFFFFFFFFFFFFFC90FDAA2")
    assert hex_text.endswith("FFFFFFFFFFFFFFFF")


def test_two_keypairs_agree_on_the_shared_secret():
    priv_a, pub_a = dh_keypair()
    priv_b, pub_b = dh_keypair()
    assert priv_a.bit_length() == 256 and priv_b.bit_length() == 256
    shared = dh_shared(priv_a, pub_b)
    assert shared == dh_shared(priv_b, pub_a)
    assert len(shared) == 256


@pytest.mark.parametrize("bad", [0, 1, P - 1, P])
def test_dh_shared_refuses_out_of_range_public_keys(bad):
    private, _ = dh_keypair()
    with pytest.raises(ValueError):
        dh_shared(private, bad)


def test_session_key_depends_on_code_and_both_publics():
    shared = b"\x01" * 256
    base = session_key(shared, "12345678", 1000, 2000)
    assert len(base) == 32
    assert session_key(shared, "12345679", 1000, 2000) != base
    assert session_key(shared, "12345678", 1001, 2000) != base
    assert session_key(shared, "12345678", 1000, 2001) != base
    assert session_key(b"\x02" * 256, "12345678", 1000, 2000) != base


def test_proof_differs_between_client_and_server():
    key = session_key(b"\x03" * 256, "12345678", 5, 7)
    assert proof(key, "client") != proof(key, "server")
    with pytest.raises(ValueError):
        proof(key, "autre")


def test_seal_round_trip_and_wrong_key_does_not_reveal_the_secret():
    secret = new_secret()
    key = session_key(b"\x04" * 256, "12345678", 5, 7)
    sealed = seal(key, secret)
    assert sealed != secret
    assert unseal(key, sealed) == secret
    other = session_key(b"\x05" * 256, "12345678", 5, 7)
    assert unseal(other, sealed) != secret


# --- signature des appels ----------------------------------------------------------------------------

BODY = b'{"a": 1}'


def _valid(path="/cluster/ping?x=1", method="POST", body=BODY, ts=int(NOW), secret=SECRET_A, now=NOW):
    signature = sign(secret, method, path, body, ts)
    return verify(SECRET_A, method, path, body, str(ts), signature, now)


def test_signature_is_valid_for_the_same_request():
    assert _valid() is True


def test_altered_body_is_refused():
    ts = int(NOW)
    signature = sign(SECRET_A, "POST", "/cluster/x", BODY, ts)
    assert verify(SECRET_A, "POST", "/cluster/x", b'{"a": 2}', str(ts), signature, NOW) is False


def test_other_method_or_path_is_refused():
    ts = int(NOW)
    signature = sign(SECRET_A, "POST", "/cluster/x", BODY, ts)
    assert verify(SECRET_A, "GET", "/cluster/x", BODY, str(ts), signature, NOW) is False
    assert verify(SECRET_A, "POST", "/cluster/y", BODY, str(ts), signature, NOW) is False


def test_other_query_string_is_refused():
    ts = int(NOW)
    signature = sign(SECRET_A, "GET", "/cluster/x?a=1", b"", ts)
    assert verify(SECRET_A, "GET", "/cluster/x?a=2", b"", str(ts), signature, NOW) is False
    assert verify(SECRET_A, "GET", "/cluster/x", b"", str(ts), signature, NOW) is False


@pytest.mark.parametrize("offset", [301, -301])
def test_timestamp_outside_the_window_is_refused(offset):
    ts = int(NOW) + offset
    signature = sign(SECRET_A, "GET", "/cluster/ping", b"", ts)
    assert verify(SECRET_A, "GET", "/cluster/ping", b"", str(ts), signature, NOW) is False


@pytest.mark.parametrize("offset", [299, -299])
def test_timestamp_inside_the_window_is_accepted(offset):
    ts = int(NOW) + offset
    signature = sign(SECRET_A, "GET", "/cluster/ping", b"", ts)
    assert verify(SECRET_A, "GET", "/cluster/ping", b"", str(ts), signature, NOW) is True


def test_missing_headers_are_refused():
    signature = sign(SECRET_A, "GET", "/cluster/ping", b"", int(NOW))
    assert verify(SECRET_A, "GET", "/cluster/ping", b"", None, signature, NOW) is False
    assert verify(SECRET_A, "GET", "/cluster/ping", b"", str(int(NOW)), None, NOW) is False


@pytest.mark.parametrize("stamp", ["1.5", "abc", "", "+1800000000", " 1800000000"])
def test_non_integer_timestamp_is_refused(stamp):
    signature = sign(SECRET_A, "GET", "/cluster/ping", b"", int(NOW))
    assert verify(SECRET_A, "GET", "/cluster/ping", b"", stamp, signature, NOW) is False


def test_wrong_secret_is_refused_and_never_raises():
    ts = int(NOW)
    signature = sign(SECRET_B, "GET", "/cluster/ping", b"", ts)
    assert verify(SECRET_A, "GET", "/cluster/ping", b"", str(ts), signature, NOW) is False
    assert verify("pas-du-hexa", "GET", "/cluster/ping", b"", str(ts), signature, NOW) is False
    assert verify(None, "GET", "/cluster/ping", b"", str(ts), signature, NOW) is False


def test_signed_request_is_accepted_by_verify():
    req = signed_request(SECRET_A, "POST", "http://127.0.0.1:9/cluster/x?q=1", body=BODY, now=NOW)
    assert req.get_method() == "POST"
    assert req.get_header("Content-type") == "application/json"
    assert verify(
        SECRET_A,
        "POST",
        "/cluster/x?q=1",
        BODY,
        req.get_header("X-one-timestamp"),
        req.get_header("X-one-signature"),
        NOW,
    )


# --- config ------------------------------------------------------------------------------------------


@pytest.mark.parametrize("bad", ["abc", "g" * 64, "a" * 63, "a" * 65])
def test_invalid_cluster_secret_is_refused_at_load(tmp_path, bad):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"cluster_secret": bad}), encoding="utf-8")
    with pytest.raises(ValueError, match="cluster_secret"):
        load_config(path)


def test_valid_cluster_secret_is_loaded(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"cluster_secret": new_secret()}), encoding="utf-8")
    assert len(load_config(path).cluster_secret) == 64


# --- serveurs de test -----------------------------------------------------------------------------------


def js(base: str, method: str, path: str, payload=None, headers=None) -> tuple[int, dict]:
    status, _, raw = raw_call(
        base, method, path, None if payload is None else json.dumps(payload).encode(), headers
    )
    return status, json.loads(raw) if raw else {}


def raw_call(base: str, method: str, path: str, data: bytes | None = None, headers=None):
    """Requete HTTP reelle. Rend (statut, en-tetes en minuscules, corps texte)."""
    parts = urlsplit(base)
    conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=TIMEOUT)
    try:
        hdrs = dict(headers or {})
        if data is not None:
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=data, headers=hdrs)
        resp = conn.getresponse()
        seen = {name.lower(): value for name, value in resp.getheaders()}
        return resp.status, seen, resp.read().decode("utf-8")
    finally:
        conn.close()


def signed_headers(secret: str, method: str, url: str, body: bytes | None = None, now: float | None = None):
    req = signed_request(secret, method, url, body=body, now=now)
    return {
        "X-One-Timestamp": req.get_header("X-one-timestamp"),
        "X-One-Signature": req.get_header("X-one-signature"),
    }


@pytest.fixture
def node(tmp_path):
    """Lance un serveur : `node(name, role=..., cluster_secret=..., api_key=...)` rend (engine, base)."""
    made = []

    def build(name, role="replica", cluster_secret=None, api_key=None):
        folder = tmp_path / name
        engine = Engine(
            Config(role=role, models_dir=folder / "models", cluster_secret=cluster_secret, api_key=api_key),
            config_path=folder / "config.json",
            node_name=name,
        )
        srv = make_server(engine, "127.0.0.1", 0)
        thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        made.append((srv, thread))
        return engine, f"http://127.0.0.1:{srv.server_address[1]}"

    yield build
    for srv, thread in made:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=TIMEOUT)


@pytest.fixture
def recorded(monkeypatch):
    """Enregistre les corps echanges par urllib pendant le test (requetes et reponses)."""
    bodies: list[bytes] = []
    original = urllib.request.urlopen

    def spy(req, *args, **kwargs):
        if isinstance(req, urllib.request.Request) and req.data:
            bodies.append(req.data)
        resp = original(req, *args, **kwargs)
        data = resp.read()
        bodies.append(data)
        return io.BytesIO(data)

    monkeypatch.setattr(urllib.request, "urlopen", spy)
    return bodies


def master_url(base: str) -> str:
    return f"127.0.0.1:{urlsplit(base).port}"


# --- bout en bout : appairage ----------------------------------------------------------------------------


def test_pairing_gives_both_nodes_the_same_secret_saved_on_disk(node):
    master, mbase = node("master", role="master")
    replica, rbase = node("replica", role="replica")
    status, obj = js(mbase, "POST", "/admin/cluster/pairing-code")
    assert status == 200 and len(obj["code"]) == 8 and obj["expires_at"] > 0

    status, obj = js(rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": obj["code"]})
    assert (status, obj["joined"]) == (200, True)

    secret = replica.config.cluster_secret
    assert master.config.cluster_secret == secret
    assert len(secret) == 64 and all(c in "0123456789abcdef" for c in secret)
    for config_path in (master.config_path, replica.config_path):
        assert json.loads(config_path.read_text(encoding="utf-8"))["cluster_secret"] == secret
    master_state = js(mbase, "GET", "/admin/state")[1]
    replica_state = js(rbase, "GET", "/admin/state")[1]
    assert master_state["cluster"] == replica_state["cluster"] == discovery.cluster_tag(secret)
    assert (master_state["role"], replica_state["role"]) == ("master", "replica")


def test_a_used_code_cannot_be_reused_and_a_new_code_gives_the_same_secret(node):
    master, mbase = node("master", role="master")
    first, rbase = node("first", role="replica")
    second, sbase = node("second", role="replica")
    code = js(mbase, "POST", "/admin/cluster/pairing-code")[1]["code"]
    assert js(rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": code})[0] == 200

    status, obj = js(sbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": code})
    assert (status, obj["error"]["type"]) == (502, "join_failed")
    assert second.config.cluster_secret is None

    new_code = js(mbase, "POST", "/admin/cluster/pairing-code")[1]["code"]
    assert js(sbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": new_code})[0] == 200
    assert second.config.cluster_secret == first.config.cluster_secret == master.config.cluster_secret


def test_wrong_code_is_502_and_counts_against_the_master(node):
    master, mbase = node("master", role="master")
    replica, rbase = node("replica", role="replica")
    code = js(mbase, "POST", "/admin/cluster/pairing-code")[1]["code"]
    status, obj = js(
        rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": wrong_code(code)}
    )
    assert (status, obj["error"]["type"]) == (502, "join_failed")
    assert replica.config.cluster_secret is None
    assert master.pairing.active is True
    assert master.pairing._failures == 1


def test_five_wrong_codes_close_the_right_one_too(node):
    master, mbase = node("master", role="master")
    replica, rbase = node("replica", role="replica")
    code = js(mbase, "POST", "/admin/cluster/pairing-code")[1]["code"]
    for _ in range(MAX_FAILURES):
        js(rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": wrong_code(code)})
    assert master.pairing.active is False
    status, obj = js(rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": code})
    assert (status, obj["error"]["type"]) == (502, "join_failed")
    assert replica.config.cluster_secret is None


def test_no_active_code_is_502_and_pairing_closed_on_start(node):
    _, mbase = node("master", role="master")
    _, rbase = node("replica", role="replica")
    status, obj = js(rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": "12345678"})
    assert (status, obj["error"]["type"]) == (502, "join_failed")
    status, obj = js(mbase, "POST", "/cluster/join/start", {"name": "x", "public": hex(dh_keypair()[1])})
    assert (status, obj["error"]["type"]) == (403, "pairing_closed")


def test_neither_the_code_nor_the_secret_appear_in_pairing_bodies(node, recorded):
    master, mbase = node("master", role="master")
    replica, rbase = node("replica", role="replica")
    code = js(mbase, "POST", "/admin/cluster/pairing-code")[1]["code"]
    assert js(rbase, "POST", "/admin/cluster/join", {"master": master_url(mbase), "code": code})[0] == 200
    secret = replica.config.cluster_secret
    assert recorded, "aucun corps enregistre : le test n'observe rien"
    for raw in recorded:
        assert secret.encode() not in raw
        assert code.encode() not in raw


def test_pairing_code_on_a_replica_is_409(node):
    _, rbase = node("replica", role="replica")
    status, obj = js(rbase, "POST", "/admin/cluster/pairing-code")
    assert (status, obj["error"]["type"]) == (409, "not_master")


def test_join_start_refuses_invalid_public_keys(node):
    _, mbase = node("master", role="master")
    js(mbase, "POST", "/admin/cluster/pairing-code")
    for body in ({"name": "x", "public": "0"}, {"name": "x", "public": "zz"}, {"name": "x"}):
        status, obj = js(mbase, "POST", "/cluster/join/start", body)
        assert (status, obj["error"]["type"]) == (400, "invalid_request_error")


def test_join_finish_with_unknown_session_is_403_bad_session(node):
    _, mbase = node("master", role="master")
    js(mbase, "POST", "/admin/cluster/pairing-code")
    status, obj = js(mbase, "POST", "/cluster/join/finish", {"session": "inconnue", "proof": "00"})
    assert (status, obj["error"]["type"]) == (403, "bad_session")


def test_admin_cluster_routes_refuse_non_loopback(node, monkeypatch):
    _, mbase = node("master", role="master")
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    assert js(mbase, "POST", "/admin/cluster/pairing-code")[0] == 403
    assert js(mbase, "POST", "/admin/cluster/leave")[0] == 403
    assert js(mbase, "POST", "/admin/cluster/join", {"master": "x:1", "code": "1"})[0] == 403


# --- bout en bout : signature ----------------------------------------------------------------------------


def test_ping_needs_a_valid_signature(node):
    _, base = node("n", cluster_secret=SECRET_A)
    url = base + "/cluster/ping"
    assert js(base, "GET", "/cluster/ping")[0] == 401
    status, _, raw = raw_call(base, "GET", "/cluster/ping", headers=signed_headers(SECRET_A, "GET", url))
    assert status == 200
    assert json.loads(raw) == {"name": "n", "version": VERSION}


def test_ping_with_another_secret_is_401(node):
    _, base = node("n", cluster_secret=SECRET_A)
    url = base + "/cluster/ping"
    status, _, raw = raw_call(base, "GET", "/cluster/ping", headers=signed_headers(SECRET_B, "GET", url))
    assert status == 401
    assert json.loads(raw)["error"]["type"] == "bad_signature"


def test_ping_with_a_ten_minute_old_timestamp_is_401(node):
    _, base = node("n", cluster_secret=SECRET_A)
    url = base + "/cluster/ping"
    old = signed_headers(SECRET_A, "GET", url, now=time.time() - 600)
    assert raw_call(base, "GET", "/cluster/ping", headers=old)[0] == 401


def test_server_without_secret_refuses_every_signed_call(node):
    _, base = node("n", cluster_secret=None)
    url = base + "/cluster/ping"
    assert raw_call(base, "GET", "/cluster/ping", headers=signed_headers(SECRET_A, "GET", url))[0] == 401


def test_signed_post_with_altered_body_is_401_and_valid_one_passes(node):
    _, base = node("n", cluster_secret=SECRET_A)
    url = base + "/cluster/echo"
    body = b'{"x": 1}'
    headers = signed_headers(SECRET_A, "POST", url, body=body)
    assert raw_call(base, "POST", "/cluster/echo", data=b'{"x": 2}', headers=headers)[0] == 401
    # Signature valide : la route n'existe pas, donc 404 (la signature a passe).
    assert raw_call(base, "POST", "/cluster/echo", data=body, headers=headers)[0] == 404


def test_cluster_body_over_one_megabyte_is_413(node):
    _, base = node("n", cluster_secret=SECRET_A)
    big = b'{"public": "' + b"a" * (1024 * 1024) + b'"}'
    status, _, raw = raw_call(base, "POST", "/cluster/join/start", data=big)
    assert status == 413
    assert json.loads(raw)["error"]["type"] == "payload_too_large"


def test_ping_ignores_the_api_key_but_v1_still_requires_it(node):
    _, base = node("n", cluster_secret=SECRET_A, api_key=KEY)
    url = base + "/cluster/ping"
    assert raw_call(base, "GET", "/cluster/ping", headers=signed_headers(SECRET_A, "GET", url))[0] == 200
    assert raw_call(base, "GET", "/v1/models")[0] == 401


def test_leave_erases_the_secret_in_memory_and_on_disk(node):
    engine, base = node("n", cluster_secret=SECRET_A)
    engine.set_cluster_secret(SECRET_A)
    assert js(base, "POST", "/admin/cluster/leave") == (200, {"joined": False})
    assert engine.config.cluster_secret is None
    saved = json.loads(engine.config_path.read_text(encoding="utf-8"))
    assert saved["cluster_secret"] is None
    url = base + "/cluster/ping"
    assert raw_call(base, "GET", "/cluster/ping", headers=signed_headers(SECRET_A, "GET", url))[0] == 401
