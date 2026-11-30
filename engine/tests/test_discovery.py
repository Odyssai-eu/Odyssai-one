"""Decouverte Bonjour : analyse des sorties de `dns-sd`, annonce, recherche, et Engine en mode replica.

Le vrai `/usr/bin/dns-sd` n'est jamais lance : `fake_dns_sd.py` rejoue ses sorties.
Attentes par boucles bornees sur un etat observable, jamais de delai fixe comme synchronisation.
"""

import hashlib
import json
import os
import shlex
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import one.server as server
import pytest
from fake_dns_sd import resolve_file_name
from one import VERSION, discovery
from one.app import Engine
from one.config import Config
from one.discovery import Advertiser, Browser, cluster_tag, parse_browse_line, parse_resolve_block, txt_args
from one.supervisor import Runner

HERE = Path(__file__).resolve().parent
FAKE_DNS = HERE / "fake_dns_sd.py"
FAKE_RUNNER = HERE / "fake_runner.py"
SERVICE = "_odyssai-one._tcp"
TIMEOUT = 5

# Sorties reelles de `dns-sd` (macOS, 2026-11-27). Ne pas modifier.
BROWSE_ADD_IF1 = "22:17:59.805  Add        3   1 local.               _odyssai-one._tcp.   Probe One (test)"
BROWSE_ADD_IF17 = "22:17:59.805  Add        3  17 local.               _odyssai-one._tcp.   Probe One (test)"
BROWSE_ADD_IF14 = "22:17:59.805  Add        2  14 local.               _odyssai-one._tcp.   Probe One (test)"
BROWSE_RMV_IF1 = "22:18:03.955  Rmv        0   1 local.               _odyssai-one._tcp.   Probe One (test)"
BROWSE_RMV_IF17 = "22:18:04.033  Rmv        1  17 local.               _odyssai-one._tcp.   Probe One (test)"
BROWSE_RMV_IF14 = "22:18:04.033  Rmv        0  14 local.               _odyssai-one._tcp.   Probe One (test)"
BROWSE_HEADER = "Timestamp     A/R    Flags  if Domain               Service Type         Instance Name"
BROWSE_STARTING = "22:17:59.804  ...STARTING..."

RESOLVE_REAL = (
    """Lookup Probe One (test)._odyssai-one._tcp.local
DATE: ---Fri 27 Nov 2026---
22:17:59.805  ...STARTING...
22:17:59.806  Probe\\032One\\032(test)._odyssai-one._tcp.local. """
    + """can be reached at mbp-m5-32.local.:48686 (interface 14) Flags: 1
 role=master version=0.1.0 model=a\\ b cluster=1a2b3c4d
22:17:59.806  Probe\\032One\\032(test)._odyssai-one._tcp.local. """
    + """can be reached at mbp-m5-32.local.:48686 (interface 14)
 role=master version=0.1.0 model=a\\ b cluster=1a2b3c4d
"""
)


# --- helpers ---------------------------------------------------------------------------------------


def wait_until(predicate, what: str) -> None:
    deadline = time.monotonic() + TIMEOUT
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError(f"{what} non atteint en {TIMEOUT} s")


def alive_pids(state: Path, kind: str | None = None) -> list[int]:
    """Pids encore vivants des faux `dns-sd` (genre R, B ou L, ou tous)."""
    folder = state / "pids"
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


def launched(state: Path, kind: str) -> int:
    """Nombre de faux `dns-sd` de ce genre lances depuis le debut du test, vivants ou non."""
    folder = state / "pids"
    if not folder.exists():
        return 0
    return sum(1 for entry in folder.iterdir() if entry.name.partition("-")[0] == kind)


def announced(state: Path) -> list[str] | None:
    """Arguments du dernier `dns-sd -R`, ou None tant qu'aucune annonce n'est ecrite (ou lisible)."""
    try:
        return json.loads((state / "announce.json").read_text(encoding="utf-8"))["args"]
    except (OSError, ValueError, KeyError):
        return None


def browse(state: Path, text: str) -> None:
    """Ajoute des lignes a `browse.txt` : le faux `dns-sd -B` les emet pendant son execution."""
    with (state / "browse.txt").open("a", encoding="utf-8") as handle:
        handle.write(text)


def add(name: str, iface: str = "1") -> str:
    return f"22:17:59.805  Add        3  {iface:>2} local.               _odyssai-one._tcp.   {name}\n"


def rmv(name: str, iface: str = "1") -> str:
    return f"22:18:03.955  Rmv        0  {iface:>2} local.               _odyssai-one._tcp.   {name}\n"


def reach_line(host: str, port: int = 48686, name: str = "Alpha Mac") -> str:
    """Seule la ligne `can be reached at` d'un bloc `dns-sd -L`, sans ligne TXT."""
    escaped = name.replace(" ", "\\032")
    return (
        f"22:17:59.806  {escaped}._odyssai-one._tcp.local. "
        f"can be reached at {host}:{port} (interface 14) Flags: 1\n"
    )


def reach_lines(name: str, host: str, port: int = 48686, txt: str = "role=replica") -> str:
    """Un bloc de `dns-sd -L` : la ligne `can be reached at` et sa ligne TXT, comme la sortie reelle."""
    return reach_line(host, port, name) + f" {txt}\n"


def write_block(state: Path, name: str, host: str, port: int = 48686, txt: str = "role=replica") -> None:
    """Fichier de resolution de `name` : l'en-tete reel puis un bloc. Le `-L` le lit des son lancement."""
    text = (
        f"Lookup {name}._odyssai-one._tcp.local\n"
        "DATE: ---Fri 27 Nov 2026---\n"
        "22:17:59.805  ...STARTING...\n" + reach_lines(name, host, port, txt)
    )
    (state / resolve_file_name(name)).write_text(text, encoding="utf-8")


def resolve_append(state: Path, name: str, text: str) -> None:
    """Ajoute des lignes au fichier de resolution de `name` : le `-L` qui le suit les emet."""
    with (state / resolve_file_name(name)).open("a", encoding="utf-8") as handle:
        handle.write(text)


def peer_names(browser: Browser) -> list[str]:
    return [peer["name"] for peer in browser.peers()]


def peer_by_name(browser: Browser, name: str) -> dict | None:
    return next((peer for peer in browser.peers() if peer["name"] == name), None)


def sync(state: Path, browser: Browser, tag: str) -> None:
    """Un pair resolvable ajoute en fin de flux : quand il apparait, tout ce qui precede est traite."""
    name = f"Sync {tag}"
    write_block(state, name, "mbp-sync.local.")
    browse(state, add(name, iface="99"))
    wait_until(lambda: name in peer_names(browser), f"synchronisation {tag}")


def make_model(root: Path, name: str, mode: str = "gen") -> str:
    folder = root / name
    folder.mkdir()
    (folder / "mode.txt").write_text(mode, encoding="utf-8")
    return str(folder)


def runner_factory(path: str) -> Runner:
    mode = (Path(path) / "mode.txt").read_text(encoding="utf-8").strip()
    return Runner([sys.executable, str(FAKE_RUNNER), mode], {"MLX_WORLD_SIZE": "1"})


@pytest.fixture
def fake_dns(tmp_path, monkeypatch):
    """Lanceur `dns-sd` factice (script sh qui fait `exec` du faux). Rend (lanceur, dossier d'etat)."""
    state = tmp_path / "dns-state"
    state.mkdir()
    monkeypatch.setenv("FAKE_DNS_SD_DIR", str(state))
    launcher = tmp_path / "dns-sd"
    launcher.write_text(
        f'#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(FAKE_DNS))} "$@"\n', encoding="utf-8"
    )
    launcher.chmod(0o755)
    yield str(launcher), state
    for pid in alive_pids(state):  # filet de securite : rien ne survit a un test
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.fixture
def browsing(fake_dns):
    """Fabrique de `Browser` sur le faux, tous arretes a la fin. Rend (dossier d'etat, fabrique)."""
    launcher, state = fake_dns
    made: list[Browser] = []

    def make(own: str | None = "Moi", timeout: float = 2.0) -> Browser:
        browser = Browser(own_name=own, dns_sd=launcher, resolve_timeout_s=timeout)
        made.append(browser)
        browser.start()
        return browser

    yield state, make
    for browser in made:
        browser.stop()


# --- analyse des lignes de `dns-sd -B` -----------------------------------------------------------


def test_parse_browse_add_and_rmv_lines_as_really_printed():
    assert parse_browse_line(BROWSE_ADD_IF1) == ("add", "1", "Probe One (test)")
    assert parse_browse_line(BROWSE_ADD_IF17) == ("add", "17", "Probe One (test)")
    assert parse_browse_line(BROWSE_ADD_IF14) == ("add", "14", "Probe One (test)")
    assert parse_browse_line(BROWSE_RMV_IF1) == ("rmv", "1", "Probe One (test)")
    assert parse_browse_line(BROWSE_RMV_IF17) == ("rmv", "17", "Probe One (test)")
    assert parse_browse_line(BROWSE_RMV_IF14) == ("rmv", "14", "Probe One (test)")


def test_parse_browse_instance_name_keeps_spaces_and_parentheses():
    line = "22:00:00.000  Add  2  5 local.  _odyssai-one._tcp.  Salon de Lea (MBP #2)"
    assert parse_browse_line(line + "\n") == ("add", "5", "Salon de Lea (MBP #2)")


@pytest.mark.parametrize(
    "line",
    [
        "Browsing for _odyssai-one._tcp.local",
        "DATE: ---Fri 27 Nov 2026---",
        BROWSE_STARTING,
        BROWSE_HEADER,
        "",
        "   \n",
    ],
)
def test_parse_browse_other_lines_are_none(line):
    assert parse_browse_line(line) is None


# --- analyse de la sortie de `dns-sd -L` ---------------------------------------------------------


def test_parse_resolve_real_block():
    lines = RESOLVE_REAL.splitlines()
    assert parse_resolve_block(lines) == {
        "host": "mbp-m5-32.local",
        "port": 48686,
        "txt": {"role": "master", "version": "0.1.0", "model": "a b", "cluster": "1a2b3c4d"},
    }


def test_parse_resolve_block_without_txt_line():
    reach = "Probe\\032One\\032(test)._odyssai-one._tcp.local. can be reached at mbp-m5-32.local.:48686"
    lines = ["Lookup Probe One (test)._odyssai-one._tcp.local", f"22:17:59.806  {reach} (interface 14)"]
    assert parse_resolve_block(lines) == {"host": "mbp-m5-32.local", "port": 48686, "txt": {}}


def test_parse_resolve_without_resolution_is_none():
    assert parse_resolve_block(["Lookup Probe One (test)._odyssai-one._tcp.local", "DATE: x"]) is None
    assert parse_resolve_block([]) is None


def test_parse_resolve_empty_txt_value():
    lines = ["x can be reached at h.local.:1 (interface 2)", " model= role=master flag"]
    assert parse_resolve_block(lines)["txt"] == {"model": "", "role": "master", "flag": ""}


# --- txt_args et cluster_tag ---------------------------------------------------------------------


def test_txt_args_sorted_and_none_is_empty():
    txt = {"version": "0.1.0", "model": "a b", "cluster": None, "role": "master"}
    assert txt_args(txt) == ["cluster=", "model=a b", "role=master", "version=0.1.0"]


def test_cluster_tag_is_eight_hex_of_sha256():
    expected = hashlib.sha256(b"secret").hexdigest()[:8]
    assert cluster_tag("secret") == expected
    assert len(expected) == 8
    assert cluster_tag("") == ""
    assert cluster_tag(None) == ""


# --- Advertiser contre le faux -------------------------------------------------------------------


def test_advertiser_start_runs_the_expected_command(fake_dns):
    launcher, state = fake_dns
    txt = {"role": "master", "version": "0.1.0", "model": "a b", "cluster": "1a2b3c4d"}
    advertiser = Advertiser("Probe One (test)", 48686, txt, dns_sd=launcher)
    advertiser.start()
    try:
        wait_until(lambda: announced(state) is not None, "annonce")
        assert announced(state) == [
            "-R",
            "Probe One (test)",
            SERVICE,
            "local",
            "48686",
            "cluster=1a2b3c4d",
            "model=a b",
            "role=master",
            "version=0.1.0",
        ]
        assert advertiser.alive
    finally:
        advertiser.stop()
    assert not advertiser.alive
    assert alive_pids(state, "R") == []


def test_advertiser_double_start_runs_one_process(fake_dns):
    launcher, state = fake_dns
    advertiser = Advertiser("Moi", 48686, {"role": "replica"}, dns_sd=launcher)
    try:
        advertiser.start()
        advertiser.start()
        wait_until(lambda: announced(state) is not None, "annonce")
        assert launched(state, "R") == 1
        assert len(alive_pids(state, "R")) == 1
    finally:
        advertiser.stop()
    assert alive_pids(state, "R") == []


def test_advertiser_update_relaunches_with_new_txt(fake_dns):
    launcher, state = fake_dns
    advertiser = Advertiser("Moi", 48686, {"role": "master", "model": ""}, dns_sd=launcher)
    try:
        advertiser.start()
        wait_until(lambda: announced(state) is not None, "annonce")
        first_pid = json.loads((state / "announce.json").read_text(encoding="utf-8"))["pid"]

        advertiser.update({"role": "master", "model": ""})  # TXT inchange : rien ne relance
        assert launched(state, "R") == 1

        advertiser.update({"role": "master", "model": "m1"})
        wait_until(lambda: announced(state) is not None and "model=m1" in announced(state), "nouveau TXT")
        assert launched(state, "R") == 2
        assert len(alive_pids(state, "R")) == 1
        assert first_pid not in alive_pids(state, "R")
    finally:
        advertiser.stop()
    assert alive_pids(state, "R") == []


def test_advertiser_missing_dns_sd_does_not_raise(tmp_path):
    advertiser = Advertiser("Moi", 48686, {}, dns_sd=str(tmp_path / "absent"))
    advertiser.start()
    assert not advertiser.alive
    assert advertiser.error
    advertiser.stop()


# --- Browser contre le faux ----------------------------------------------------------------------


def test_two_peers_resolved_sorted_and_own_name_excluded(browsing):
    state, make = browsing
    write_block(state, "Beta Mac", "mbp-beta.local.", port=50001, txt="role=replica model=m2")
    write_block(state, "Alpha Mac", "mbp-alpha.local.", port=50000, txt="role=master cluster=ab")
    write_block(state, "Moi", "mbp-moi.local.")
    browser = make()
    browse(state, add("Beta Mac") + add("Alpha Mac") + add("Moi"))
    sync(state, browser, "deux")

    peers = [peer for peer in browser.peers() if not peer["name"].startswith("Sync ")]
    assert peers == [
        {
            "name": "Alpha Mac",
            "host": "mbp-alpha.local",
            "port": 50000,
            "txt": {"role": "master", "cluster": "ab"},
        },
        {
            "name": "Beta Mac",
            "host": "mbp-beta.local",
            "port": 50001,
            "txt": {"role": "replica", "model": "m2"},
        },
    ]
    assert "Moi" not in peer_names(browser)


def test_peer_stays_until_every_interface_is_gone(browsing):
    state, make = browsing
    write_block(state, "Alpha Mac", "mbp-alpha.local.")
    browser = make()
    browse(state, add("Alpha Mac", "1") + add("Alpha Mac", "17") + add("Alpha Mac", "14"))
    wait_until(lambda: "Alpha Mac" in peer_names(browser), "Alpha Mac resolu")
    assert launched(state, "L") == 1  # une seule resolution pour trois interfaces

    browse(state, rmv("Alpha Mac", "1") + rmv("Alpha Mac", "17"))
    sync(state, browser, "partiel")
    assert "Alpha Mac" in peer_names(browser)

    browse(state, rmv("Alpha Mac", "14"))
    sync(state, browser, "fin")
    assert "Alpha Mac" not in peer_names(browser)


def test_unresolved_peer_is_absent_while_its_lookup_stays_open(browsing):
    state, make = browsing
    browser = make(timeout=0.5)
    browse(state, add("Muet"))
    sync(state, browser, "muet")
    wait_until(lambda: launched(state, "L") == 2, "resolutions lancees")
    # Le `-L` d'un pair annonce reste ouvert, meme sans bloc : le pair n'est pas liste pour autant.
    assert len(alive_pids(state, "L")) == 2
    assert "Muet" not in peer_names(browser)


def test_resolved_peer_gets_its_new_txt_without_browse_event(browsing):
    state, make = browsing
    write_block(state, "Alpha Mac", "mbp-alpha.local.", txt="role=replica cluster=")
    browser = make()
    browse(state, add("Alpha Mac"))
    wait_until(lambda: peer_by_name(browser, "Alpha Mac") is not None, "Alpha Mac resolu")
    browse_before = (state / "browse.txt").read_text(encoding="utf-8")

    # Le pair rejoint un cluster : son TXT change, sans Rmv ni Add dans la recherche.
    new_block = reach_lines("Alpha Mac", "mbp-alpha.local.", txt="role=replica cluster=abc")
    resolve_append(state, "Alpha Mac", new_block)
    wait_until(lambda: peer_by_name(browser, "Alpha Mac")["txt"].get("cluster") == "abc", "TXT relu")
    assert (state / "browse.txt").read_text(encoding="utf-8") == browse_before
    assert peer_by_name(browser, "Alpha Mac")["txt"] == {"role": "replica", "cluster": "abc"}


def test_one_lookup_per_announced_peer_then_none_after_its_removal(browsing):
    state, make = browsing
    write_block(state, "Alpha Mac", "mbp-alpha.local.")
    browser = make()
    browse(state, add("Alpha Mac", "1") + add("Alpha Mac", "17"))
    wait_until(lambda: peer_by_name(browser, "Alpha Mac") is not None, "Alpha Mac resolu")
    sync(state, browser, "barriere")  # le second Add d'Alpha est traite avant le compte
    assert launched(state, "L") == 2  # Alpha et Sync : une seule resolution par pair
    assert len(alive_pids(state, "L")) == 2

    browse(state, rmv("Alpha Mac", "1") + rmv("Alpha Mac", "17"))
    wait_until(lambda: peer_by_name(browser, "Alpha Mac") is None, "Alpha Mac retire")
    wait_until(lambda: len(alive_pids(state, "L")) == 1, "resolution d'Alpha tuee")  # Sync reste annonce

    browser.stop()
    assert alive_pids(state) == []


def test_block_without_txt_line_is_empty_and_the_next_block_is_kept(browsing):
    state, make = browsing
    # Premier bloc sans ligne TXT, suivi directement du second bloc (autre hote, autre port).
    first = reach_line("mbp-alpha.local.", 48686)
    second = reach_line("mbp-beta.local.", 48687)
    (state / resolve_file_name("Alpha Mac")).write_text(first + second, encoding="utf-8")
    browser = make()
    browse(state, add("Alpha Mac"))

    # Le premier bloc n'a pas de ligne TXT : il est complet, vide, des que le second commence.
    wait_until(lambda: peer_by_name(browser, "Alpha Mac") is not None, "premier bloc")
    assert peer_by_name(browser, "Alpha Mac") == {
        "name": "Alpha Mac",
        "host": "mbp-alpha.local",
        "port": 48686,
        "txt": {},
    }

    # Le second bloc a son TXT ensuite : il remplace le premier.
    resolve_append(state, "Alpha Mac", " role=master\n")
    wait_until(lambda: peer_by_name(browser, "Alpha Mac")["host"] == "mbp-beta.local", "second bloc")
    assert peer_by_name(browser, "Alpha Mac") == {
        "name": "Alpha Mac",
        "host": "mbp-beta.local",
        "port": 48687,
        "txt": {"role": "master"},
    }


def test_stop_leaves_no_dns_sd_process(browsing):
    state, make = browsing
    browser = make(timeout=30)
    wait_until(lambda: launched(state, "B") == 1, "recherche lancee")
    browse(state, add("Muet"))
    wait_until(lambda: launched(state, "L") == 1, "resolution lancee")

    browser.stop()
    assert alive_pids(state, "B") == []
    assert alive_pids(state, "L") == []


def test_stop_closes_the_browse_pipe(browsing):
    state, make = browsing
    browser = make()
    wait_until(lambda: launched(state, "B") == 1, "recherche lancee")
    proc = browser._proc
    browser.stop()
    assert proc.stdout.closed


def test_stop_closes_the_resolve_pipes(browsing, monkeypatch):
    state, make = browsing
    made: list[subprocess.Popen] = []
    real = subprocess.Popen

    class Spy(real):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if "-L" in args[0]:
                made.append(self)

    monkeypatch.setattr(subprocess, "Popen", Spy)
    browser = make(timeout=30)
    wait_until(lambda: launched(state, "B") == 1, "recherche lancee")
    browse(state, add("Muet"))
    wait_until(lambda: launched(state, "L") == 1, "resolution lancee")

    browser.stop()
    assert made and made[-1].stdout.closed


def test_missing_dns_sd_gives_empty_peers(tmp_path):
    browser = Browser(dns_sd=str(tmp_path / "absent"))
    browser.start()
    assert browser.peers() == []
    assert browser.error
    browser.stop()


# --- Engine ----------------------------------------------------------------------------------------


def test_normal_mode_starts_no_process(fake_dns, serve, tmp_path):
    launcher, state = fake_dns
    engine = Engine(Config(mode="normal", models_dir=tmp_path / "models"), dns_sd=launcher, node_name="Moi")
    serve(engine)
    engine.start_discovery()
    assert engine.peers() == []
    assert engine.advertiser is None
    assert engine.browser is None
    assert not (state / "pids").exists()
    engine.shutdown()


def test_replica_announces_then_follows_the_loaded_model(fake_dns, serve, tmp_path):
    launcher, state = fake_dns
    config = Config(mode="replica", role="master", cluster_secret="secret", models_dir=tmp_path / "models")
    engine = Engine(
        config,
        runner_factory=runner_factory,
        load_timeout_s=TIMEOUT,
        dns_sd=launcher,
        node_name="Moi",
    )
    serve(engine)
    engine.start_discovery()
    try:
        wait_until(lambda: announced(state) is not None, "annonce")
        args = announced(state)
        assert args[:5] == ["-R", "Moi", SERVICE, "local", str(engine.listen_port)]
        assert "role=master" in args
        assert f"version={VERSION}" in args
        assert "model=" in args
        assert f"cluster={cluster_tag('secret')}" in args

        engine.load(make_model(tmp_path, "m1"))
        assert engine.wait_loaded(TIMEOUT)
        wait_until(lambda: "model=m1" in (announced(state) or []), "annonce du modele charge")
    finally:
        engine.shutdown()
    assert alive_pids(state) == []


def test_admin_peers_lists_resolved_peers(fake_dns, serve, tmp_path):
    launcher, state = fake_dns
    write_block(state, "Autre Mac", "mbp-autre.local.")
    browse(state, add("Moi") + add("Autre Mac"))
    engine = Engine(Config(mode="replica", models_dir=tmp_path / "models"), dns_sd=launcher, node_name="Moi")
    base = serve(engine)
    engine.start_discovery()
    try:
        wait_until(lambda: [p["name"] for p in fetch_peers(base)] == ["Autre Mac"], "pair visible en HTTP")
        peers = fetch_peers(base)
        assert peers[0]["host"] == "mbp-autre.local"
        assert peers[0]["port"] == 48686
    finally:
        engine.shutdown()


def fetch_peers(base: str) -> list[dict]:
    with urllib.request.urlopen(base + "/admin/peers", timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))["peers"]


def test_admin_peers_is_refused_from_non_loopback(fake_dns, serve, tmp_path, monkeypatch):
    launcher, _ = fake_dns
    engine = Engine(Config(mode="replica", models_dir=tmp_path / "models"), dns_sd=launcher, node_name="Moi")
    base = serve(engine)
    monkeypatch.setattr(server, "_is_loopback", lambda host: False)
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(base + "/admin/peers", timeout=TIMEOUT)
    assert caught.value.code == 403


def test_shutdown_leaves_no_process(fake_dns, serve, tmp_path):
    launcher, state = fake_dns
    engine = Engine(Config(mode="replica", models_dir=tmp_path / "models"), dns_sd=launcher, node_name="Moi")
    serve(engine)
    engine.start_discovery()
    wait_until(lambda: announced(state) is not None and launched(state, "B") == 1, "decouverte lancee")
    engine.shutdown()
    assert alive_pids(state) == []
    assert engine.peers() == []


# --- adresse IPv4 d'un pair ---------------------------------------------------------------------


def test_ipv4_host_asks_for_ipv4_only_and_returns_the_first_address(monkeypatch):
    asked = []

    def fake(host, port, family=0, type=0, *args):
        asked.append((host, family))
        return [(family, type, 6, "", ("192.168.86.46", 0)), (family, type, 6, "", ("192.168.86.68", 0))]

    monkeypatch.setattr(discovery.socket, "getaddrinfo", fake)
    assert discovery.ipv4_host("M4-16.local") == "192.168.86.46"
    assert asked == [("M4-16.local", discovery.socket.AF_INET)]


def test_ipv4_host_keeps_the_name_when_it_has_no_ipv4(monkeypatch):
    def fake(*args, **kwargs):
        raise discovery.socket.gaierror(8, "nodename nor servname provided")

    monkeypatch.setattr(discovery.socket, "getaddrinfo", fake)
    assert discovery.ipv4_host("inconnu.local") == "inconnu.local"


def test_ipv4_host_leaves_an_ipv4_literal_alone():
    assert discovery.ipv4_host("127.0.0.1") == "127.0.0.1"


def test_browse_line_before_ten_o_clock_starts_with_a_space():
    # Releve sur m4pro-24 le 2026-12-01 a 00:29 : l'heure est cadree a droite, la ligne commence par un espace.
    line = " 0:29:42.406  Add        3   7 local.               _odyssai-one._tcp.   mini-16b.lan"
    assert parse_browse_line(line) == ("add", "7", "mini-16b.lan")
    line = " 9:59:59.999  Rmv        0  17 local.               _odyssai-one._tcp.   m4-16.lan"
    assert parse_browse_line(line) == ("rmv", "17", "m4-16.lan")
