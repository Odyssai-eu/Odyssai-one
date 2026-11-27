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
