"""L'echantillonnage du runner mlx-lm suit la requete, sinon la famille du modele."""

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("mlx_lm")

RUNNER = Path(__file__).resolve().parents[1] / "vendor" / "runner.py"


@pytest.fixture(scope="module")
def runner():
    spec = importlib.util.spec_from_file_location("vendor_runner_sampling", RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # Lance comme script, le runner trouve ses modules voisins (loop_detect) dans son dossier.
    sys.path.insert(0, str(RUNNER.parent))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path.remove(str(RUNNER.parent))
    return module


def test_a_request_without_sampling_keys_keeps_the_family_default(runner):
    assert runner._request_sampler({"messages": []}, "mlx-community/gemma-4-e4b-it-6bit") is None


def test_request_keys_build_a_sampler_over_the_family_entry(runner, monkeypatch):
    seen = {}
    monkeypatch.setattr(runner, "make_sampler", lambda **kw: seen.update(kw) or "sampler")
    monkeypatch.setitem(runner.MODEL_SAMPLING_DEFAULTS, "famille-test", {"temp": 0.7, "min_p": 0.02})
    req = {"temperature": 1.0, "top_p": 0.95, "top_k": 64}
    assert runner._request_sampler(req, "org/Famille-Test-4b") == "sampler"
    assert seen == {"temp": 1.0, "top_p": 0.95, "min_p": 0.02, "top_k": 64}


def test_a_null_key_is_not_a_request(runner):
    assert runner._request_sampler({"temperature": None}, "org/inconnu") is None
