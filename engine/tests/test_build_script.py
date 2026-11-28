"""Tests statiques du build d'app : scripts/build_app.sh et son gabarit Info.plist. Aucun build reel ici."""

import plistlib
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "build_app.sh"
TEMPLATE = ROOT / "scripts" / "Info.plist.template"
STEPS = 14
PLIST_KEYS = {
    "CFBundleName",
    "CFBundleDisplayName",
    "CFBundleExecutable",
    "CFBundleIdentifier",
    "CFBundlePackageType",
    "CFBundleInfoDictionaryVersion",
    "CFBundleShortVersionString",
    "CFBundleVersion",
    "LSMinimumSystemVersion",
    "LSUIElement",
    "NSHighResolutionCapable",
    "NSLocalNetworkUsageDescription",
    "NSBonjourServices",
    "NSHumanReadableCopyright",
    "LSApplicationCategoryType",
}


def test_script_syntax_is_valid():
    result = subprocess.run(["bash", "-n", str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_dry_run_names_fourteen_steps_in_order_and_writes_nothing(tmp_path):
    """Copie minimale du depot dans tmp_path : le dry-run ne doit ni creer dist/ ni toucher .build-number."""
    (tmp_path / "scripts").mkdir()
    shutil.copy(SCRIPT, tmp_path / "scripts" / "build_app.sh")
    shutil.copy(TEMPLATE, tmp_path / "scripts" / "Info.plist.template")
    shutil.copy(ROOT / "VERSION", tmp_path / "VERSION")
    (tmp_path / ".build-number").write_text("41\n", encoding="utf-8")

    result = subprocess.run(
        ["bash", str(tmp_path / "scripts" / "build_app.sh"), "--dry-run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    numbers = [int(m.group(1)) for m in re.finditer(r"^==> (\d+)\. ", result.stdout, re.MULTILINE)]
    assert numbers == list(range(1, STEPS + 1))
    assert not (tmp_path / "dist").exists()
    assert (tmp_path / ".build-number").read_text(encoding="utf-8") == "41\n"


def test_dry_run_in_the_real_repo_leaves_build_state_untouched():
    before = (ROOT / ".build-number").read_bytes() if (ROOT / ".build-number").exists() else None
    dist_before = (ROOT / "dist").exists()
    result = subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    after = (ROOT / ".build-number").read_bytes() if (ROOT / ".build-number").exists() else None
    assert after == before
    assert (ROOT / "dist").exists() == dist_before


def test_template_is_a_plist_once_tokens_are_replaced():
    text = TEMPLATE.read_text(encoding="utf-8")
    assert "@VERSION@" in text
    assert "@BUILD@" in text
    info = plistlib.loads(text.replace("@VERSION@", "0.1.0").replace("@BUILD@", "7").encode("utf-8"))
    assert PLIST_KEYS <= set(info)
    assert info["CFBundleShortVersionString"] == "0.1.0"
    assert info["CFBundleVersion"] == "7"
    assert info["CFBundleExecutable"] == "OdyssaiOne"
    assert info["CFBundleIdentifier"] == "eu.odyssai.one"
    assert info["LSUIElement"] is True
    assert info["NSBonjourServices"] == ["_odyssai-one._tcp"]


def test_script_signs_with_developer_id_and_hardened_runtime():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "Developer ID Application: Dupont Sophie (U2YXX868N2)" in text
    assert "--options runtime" in text
    assert "--timestamp" in text


def test_script_has_no_hardcoded_build_number():
    text = SCRIPT.read_text(encoding="utf-8")
    assert not re.search(r"BUILD\w*=\"?\d", text)
    assert not re.search(r"build \d+\)", text)


def test_script_uses_ascii_names_and_no_emoji():
    text = SCRIPT.read_text(encoding="utf-8")
    assert all(ord(ch) < 0x2000 for ch in text)


def test_licenses_are_collected_before_signing_and_copied_to_resources():
    text = SCRIPT.read_text(encoding="utf-8")
    assert "scripts/collect_licenses.py" in text
    assert "THIRD-PARTY-LICENSES.txt" in text
    licenses_at = text.index('step 9 "Licences tierces')
    signing_at = text.index('step 11 "Signature')
    assert licenses_at < signing_at
    assert '"$ROOT/LICENSE" "$ROOT/NOTICE"' in text


def test_last_line_of_the_script_is_the_ok_echo():
    lines = [line for line in SCRIPT.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert lines[-1].startswith('echo "OK -> $FINAL v$VERSION (build $BUILD)"')
