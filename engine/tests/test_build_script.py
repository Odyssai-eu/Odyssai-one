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
    "CFBundleIconFile",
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
    assert info["CFBundleIconFile"] == "AppIcon"
    assert info["CFBundleIdentifier"] == "eu.odyssai.one"
    assert info["LSUIElement"] is True
    assert info["NSBonjourServices"] == ["_odyssai-one._tcp"]


def test_dry_run_announces_the_app_icon_copy():
    result = subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "cp assets/AppIcon.icns vers Contents/Resources/AppIcon.icns" in result.stdout


def test_script_copies_the_app_icon_into_resources():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'cp "$ROOT/assets/AppIcon.icns" "$APP/Contents/Resources/AppIcon.icns"' in text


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


MLXVLM_PINS_NAMES = [
    "mlx==0.32.5",
    "mlx-vlm @ https://github.com/Neywa-Labs/mlx-vlm/archive/f7fcdbe30c6258aee2c4cc0455f61ecfa0bd3c0d.tar.gz",
    "transformers==5.26.0",
    "mlx-lm==0.32.2",
    "mlx-audio==0.6.9",
    "mlx-embeddings @ git+https://github.com/Blaizzy/mlx-embeddings@9b28270be81211f2b8daed0041aec65ea5dc4b28",
]

MLXVLM_UNUSED_NAMES = [
    "pyarrow",
    "datasets",
    "pandas",
    "hf-xet",
]


def _unused_table_lines():
    text = SCRIPT.read_text(encoding="utf-8")
    match = re.search(r"^MLXVLM_UNUSED=\(\n(.*?)^\)", text, re.MULTILINE | re.DOTALL)
    assert match, "MLXVLM_UNUSED introuvable"
    return match.group(1).splitlines()


def test_unused_table_lists_exactly_the_four_distributions_with_comments():
    lines = [line for line in _unused_table_lines() if line.strip()]
    names = []
    for line in lines:
        m = re.match(r'^\s*"([^"]+)"\s*#\s*(.+?)\s*$', line)
        assert m, f"ligne du tableau sans commentaire : {line!r}"
        names.append(m.group(1))
        assert m.group(2).strip(), f"commentaire vide : {line!r}"
    assert names == MLXVLM_UNUSED_NAMES


def test_pins_table_lists_the_six_second_python_pins_in_order():
    text = SCRIPT.read_text(encoding="utf-8")
    match = re.search(r"^MLXVLM_PINS=\(\n(.*?)^\)", text, re.MULTILINE | re.DOTALL)
    assert match, "MLXVLM_PINS introuvable"
    names = re.findall(r'"([^"]+)"', match.group(1))
    assert names == MLXVLM_PINS_NAMES


def test_second_python_import_check_covers_serving_modules():
    text = SCRIPT.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if re.search(r'^\s*check_import "\$PY_VLM/', line)]
    assert len(lines) == 1, "une seule verification d'import pour PY_VLM attendue"
    for module in ("mlx_vlm.server.cli", "mlx_lm", "mlx_audio", "mlx_embeddings"):
        assert module in lines[0], f"{module} absent de la verification d'import de PY_VLM"
    # Les deux runners du second Python sont executes tels qu'embarques, et le pooling par configuration
    # (absent de mlx-embeddings 0.1.0) est importe.
    for needle in ("engine/vlm/runner_vlm.py", "engine/vlm/runner_embed.py", "mlx_embeddings.models.pooling"):
        assert needle in lines[0], f"{needle} absent de la verification d'import de PY_VLM"
    # Les deux familles qui fixent le commit de mlx-vlm : sans elles Inkling 2 mini ou Qwen4 ne charge pas.
    for family in ("mlx_vlm.models.inkling2", "mlx_vlm.models.qwen4_moe"):
        assert family in lines[0], f"{family} absent de la verification d'import de PY_VLM"


def test_mlxvlm_patches_are_applied_strictly_to_the_second_python_only():
    text = SCRIPT.read_text(encoding="utf-8")
    patches = sorted((SCRIPT.parent / "patches").glob("mlx-vlm-*.patch"))
    names = {p.name for p in patches}
    assert {"mlx-vlm-qwen4.patch", "mlx-vlm-deepseekocr.patch"} <= names
    for patch in patches:
        targets = re.findall(r"^diff --git a/(\S+) ", patch.read_text(encoding="utf-8"), re.MULTILINE)
        assert targets and all(t.startswith("mlx_vlm/") for t in targets), patch.name
    lines = [line for line in text.splitlines() if re.match(r"\s*run patch ", line)]
    assert len(lines) == 1
    assert "-F0" in lines[0] and '"$PY_VLM/lib/python3.12/site-packages"' in lines[0]
    assert 'for vlm_patch in "$ROOT"/scripts/patches/mlx-vlm-*.patch' in text


def test_dry_run_announces_every_mlxvlm_patch():
    result = subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    for name in ("mlx-vlm-deepseekocr.patch", "mlx-vlm-qwen4.patch"):
        assert f"scripts/patches/{name}" in result.stdout


def test_dry_run_uninstalls_after_the_second_python_install():
    result = subprocess.run(["bash", str(SCRIPT), "--dry-run"], cwd=ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
    lines = result.stdout.splitlines()
    install_at = next(
        i for i, line in enumerate(lines) if "uv pip install" in line and "python-mlxvlm" in line
    )
    uninstall_at = next(i for i, line in enumerate(lines) if "uv pip uninstall" in line)
    assert uninstall_at > install_at
    for name in MLXVLM_UNUSED_NAMES:
        assert name in lines[uninstall_at]


def test_dry_run_skip_mlxvlm_announces_no_uninstall():
    result = subprocess.run(
        ["bash", str(SCRIPT), "--dry-run", "--skip-mlxvlm"], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "uv pip uninstall" not in result.stdout


def test_uninstall_targets_py_vlm_never_py_main():
    text = SCRIPT.read_text(encoding="utf-8")
    lines = [line for line in text.splitlines() if re.search(r"^\s*run uv pip uninstall\b", line)]
    assert lines, "pas d'appel réel uv pip uninstall dans le script"
    for line in lines:
        assert "$PY_VLM" in line
        assert "$PY_MAIN" not in line


def test_bundle_carries_the_vlm_runner_and_the_second_python_loads_it():
    text = SCRIPT.read_text(encoding="utf-8")
    assert 'cp -R "$ROOT/engine/one" "$ROOT/engine/vendor" "$ROOT/engine/vlm" "$RES/engine/"' in text
    lines = [line for line in text.splitlines() if re.search(r'^\s*check_import "\$PY_VLM/', line)]
    assert len(lines) == 1
    assert "engine/vlm/runner_vlm.py" in lines[0]
    for module in (
        "mlx_vlm.speculative.drafters",
        "mlx_vlm.generate",
        "mlx_vlm.prompt_utils",
        "mlx_vlm.tools",
    ):
        assert module in lines[0], f"{module} absent de la verification d'import de PY_VLM"
