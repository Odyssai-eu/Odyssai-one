import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_vendor_matches_source_manifest():
    """engine/vendor/ est une copie figee d'OdyssAI-X : aucune modification a la main."""
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "sync_core.py"), "--check"], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout


def test_vendored_think_module_exposes_the_think_logic():
    """engine/vendor/think.py est genere depuis api.py d'OdyssAI-X : il s'importe seul."""
    from vendor import think

    for name in ("_should_filter_think", "_seed_in_think", "_split_think_stream", "_flush_think_stream"):
        assert callable(getattr(think, name))
    state = {"in_think": True, "carry": ""}
    visible, reasoning = think._split_think_stream("a</think>b", state)
    tail_visible, tail_reasoning = think._flush_think_stream(state)
    assert (visible + tail_visible, reasoning + tail_reasoning) == ("b", "a")
