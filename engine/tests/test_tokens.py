"""Compteur de jetons du noeud : depuis le chargement, total sur disque, bloc `tokens` de `/v1/status`."""

import json
import urllib.request

from one.app import Engine
from one.config import Config
from one.tokens import FILE_NAME, TokenMeter

TIMEOUT = 10
ZERO = {"in": 0, "out": 0}


def call(url: str, payload=None) -> dict:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat(base: str, n_tokens: int, prompt_tokens: int) -> dict:
    session = "test:" + json.dumps({"n_tokens": n_tokens, "prompt_tokens": prompt_tokens})
    messages = [{"role": "user", "content": "salut"}]
    return call(base + "/v1/chat/completions", {"model": "m", "messages": messages, "session_id": session})


def test_meter_counts_load_and_odo():
    meter = TokenMeter()
    meter.count_done({"event": "done", "prompt_tokens": 11, "ntoks": 4})
    meter.count_done({"event": "done", "prompt_tokens": 5})  # embeddings : rien ne sort
    meter.count_usage({"input_tokens": 3, "output_tokens": 0})
    assert meter.state() == {"since_load": {"in": 19, "out": 4}, "odo": {"in": 19, "out": 4}}


def test_reset_load_keeps_the_odo():
    meter = TokenMeter()
    meter.add(10, 2)
    meter.reset_load()
    meter.add(1, 1)
    assert meter.state() == {"since_load": {"in": 1, "out": 1}, "odo": {"in": 11, "out": 3}}


def test_values_that_are_not_counts_are_ignored():
    meter = TokenMeter()
    meter.count_done({"event": "done", "finish_reason": "cancelled"})
    meter.add(None, "12")
    meter.add(-4, True)
    meter.count_usage(None)
    assert meter.state() == {"since_load": ZERO, "odo": ZERO}


def test_odo_survives_a_restart(tmp_path):
    path = tmp_path / FILE_NAME
    TokenMeter(path).add(100, 20)
    assert json.loads(path.read_text()) == {"in": 100, "out": 20}
    again = TokenMeter(path)
    again.add(1, 1)
    assert again.state() == {"since_load": {"in": 1, "out": 1}, "odo": {"in": 101, "out": 21}}


def test_unreadable_file_is_set_aside_not_overwritten(tmp_path):
    path = tmp_path / FILE_NAME
    path.write_text("{pas du json", encoding="utf-8")
    meter = TokenMeter(path)
    assert meter.state()["odo"] == ZERO
    assert (tmp_path / "tokens.json.illisible").read_text(encoding="utf-8") == "{pas du json"


def test_status_carries_the_tokens_of_served_requests(runner, serve, tmp_path):
    engine = Engine(Config(), runner=runner, model_id="m", config_path=tmp_path / "config.json")
    base = serve(engine)
    assert call(base + "/v1/status")["tokens"] == {"since_load": ZERO, "odo": ZERO}
    assert chat(base, n_tokens=4, prompt_tokens=11)["usage"]["total_tokens"] == 15
    chat(base, n_tokens=2, prompt_tokens=3)
    expected = {"in": 14, "out": 6}
    assert call(base + "/v1/status")["tokens"] == {"since_load": expected, "odo": expected}
    assert json.loads((tmp_path / FILE_NAME).read_text()) == expected
    # `/admin/state` ne change pas : le compteur n'est montre que par `/v1/status`.
    assert "tokens" not in call(base + "/admin/state")
