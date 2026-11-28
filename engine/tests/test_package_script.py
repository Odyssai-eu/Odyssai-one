"""Tests statiques et dry-run de scripts/package_dmg.sh. Aucun test ne soumet quoi que ce soit a Apple."""

import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "package_dmg.sh"
STEPS = 10


def read_script() -> str:
    return SCRIPT.read_text(encoding="utf-8")


def test_script_syntax_is_valid():
    result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_dry_run_names_ten_steps_in_order_and_creates_nothing(tmp_path):
    out = tmp_path / "out"
    result = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", "--out", str(out)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    numbers = [int(m.group(1)) for m in re.finditer(r"^==> (\d+)\. ", result.stdout, re.MULTILINE)]
    assert numbers == list(range(1, STEPS + 1))
    assert not out.exists()
    assert list(tmp_path.iterdir()) == []


def test_script_contains_the_notarization_and_dmg_commands():
    text = read_script()
    for needle in (
        "notarytool submit",
        "stapler staple",
        "stapler validate",
        "hdiutil create",
        "--timestamp",
    ):
        assert needle in text, needle


def test_script_does_not_use_the_obsolete_keychain_profile():
    assert "telemak-notary" not in read_script()


def test_version_is_read_from_the_info_plist_not_from_build_number():
    text = read_script()
    assert "CFBundleShortVersionString" in text
    assert "CFBundleVersion" in text
    assert ".build-number" not in text


def test_missing_app_fails_and_names_the_path(tmp_path):
    missing = tmp_path / "absent.app"
    result = subprocess.run(
        ["bash", str(SCRIPT), "--app", str(missing), "--out", str(tmp_path / "out")],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert str(missing) in result.stderr
    assert not (tmp_path / "out").exists()
