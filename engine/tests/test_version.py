import re
import tomllib
from pathlib import Path

from one import VERSION

PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def test_version_is_semver():
    assert re.fullmatch(r"\d+\.\d+\.\d+", VERSION)


def test_pyproject_carries_the_same_version():
    assert tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]["version"] == VERSION
