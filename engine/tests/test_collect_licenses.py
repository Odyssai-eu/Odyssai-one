"""Tests for scripts/collect_licenses.py: fake site-packages and fake vendor in tmp_path. No network."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "collect_licenses.py"

_spec = importlib.util.spec_from_file_location("collect_licenses", SCRIPT)
collect = importlib.util.module_from_spec(_spec)
sys.modules["collect_licenses"] = collect  # dataclasses resolve the module by name
_spec.loader.exec_module(collect)


def make_dist(root: Path, dirname: str, metadata: str, files: dict[str, str | bytes] | None = None) -> Path:
    dist = root / f"{dirname}.dist-info"
    dist.mkdir(parents=True)
    (dist / "METADATA").write_text(metadata, encoding="utf-8")
    for rel, content in (files or {}).items():
        target = dist / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(content, bytes):
            target.write_bytes(content)
        else:
            target.write_text(content, encoding="utf-8")
    return dist


def meta(name: str, version: str, *extra: str) -> str:
    lines = ["Metadata-Version: 2.4", f"Name: {name}", f"Version: {version}", *extra]
    return "\n".join(lines) + "\n\nDescription body.\n"


@pytest.fixture
def fake_site(tmp_path):
    site = tmp_path / "site-a"
    site.mkdir()
    make_dist(
        site,
        "alpha-1.0",
        meta("alpha", "1.0"),
        {"LICENSE": "ALPHA root text\n"},
    )
    make_dist(
        site,
        "beta-2.0",
        meta("beta", "2.0"),
        {"licenses/LICENSE.txt": "BETA text\n", "licenses/sub/NOTICE": "BETA notice\n"},
    )
    make_dist(site, "gamma-3.0", meta("gamma", "3.0", "License-Expression: MIT"))
    make_dist(
        site,
        "delta-4.0",
        meta("delta", "4.0", "Classifier: License :: OSI Approved :: BSD License"),
    )
    make_dist(site, "epsilon-5.0", meta("epsilon", "5.0"))
    return site


@pytest.fixture
def fake_vendor(tmp_path):
    vendor = tmp_path / "vendor"
    (vendor / "decision").mkdir(parents=True)
    (vendor / "decision" / "LICENSE-eikos").write_text("eikos MIT license\n", encoding="utf-8")
    (vendor / "decision" / "d3").mkdir()
    (vendor / "decision" / "d3" / "LICENSE-APACHE-2.0.txt").write_text("Apache text\n", encoding="utf-8")
    (vendor / "runner.py").write_text("print('not a license')\n", encoding="utf-8")
    return vendor


def run(args, **kwargs):
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, **kwargs)


def build(tmp_path, site_packages, vendor, python_license=None, name="out.txt"):
    output = tmp_path / name
    args = []
    for folder in site_packages:
        args += ["--site-packages", str(folder)]
    args += ["--vendor", str(vendor), "--output", str(output)]
    if python_license is not None:
        args += ["--python-license", str(python_license)]
    result = run(args)
    return result, output


def test_entries_are_sorted_and_carry_every_license_text(tmp_path, fake_site, fake_vendor):
    result, output = build(tmp_path, [fake_site], fake_vendor)
    assert result.returncode == 0, result.stderr.decode()
    text = output.read_text(encoding="utf-8")
    names = [line for line in text.splitlines() if line.startswith("--- ")]
    assert names == [
        "--- alpha 1.0 ---",
        "--- beta 2.0 ---",
        "--- delta 4.0 ---",
        "--- epsilon 5.0 ---",
        "--- gamma 3.0 ---",
    ]
    assert "ALPHA root text" in text
    assert "BETA text" in text
    assert "BETA notice" in text
    assert "[file: licenses/LICENSE.txt]" in text
    assert "[file: licenses/sub/NOTICE]" in text


def test_sort_is_case_insensitive(tmp_path, fake_vendor):
    site = tmp_path / "site"
    site.mkdir()
    make_dist(site, "zeta-1", meta("zeta", "1"))
    make_dist(site, "Alpha-1", meta("Alpha", "1"))
    make_dist(site, "mid-1", meta("mid", "1"))
    _, output = build(tmp_path, [site], fake_vendor)
    names = [line for line in output.read_text(encoding="utf-8").splitlines() if line.startswith("--- ")]
    assert names == ["--- Alpha 1 ---", "--- mid 1 ---", "--- zeta 1 ---"]


def test_undeclared_distributions_use_metadata_then_classifiers_then_default(
    tmp_path, fake_site, fake_vendor
):
    _, output = build(tmp_path, [fake_site], fake_vendor)
    text = output.read_text(encoding="utf-8")
    assert "Declared license: MIT" in text
    assert "Declared license: OSI Approved :: BSD License" in text
    assert "Declared license: undeclared license" in text


def test_summary_is_exact(tmp_path, fake_site, fake_vendor):
    _, output = build(tmp_path, [fake_site], fake_vendor)
    text = output.read_text(encoding="utf-8")
    summary = text.split("\nSummary\n")[1]
    lines = [line for line in summary.splitlines() if line.strip() and not line.startswith("=")]
    assert lines == [
        "Python distributions: 5",
        "Without license file: 3",
        "  - delta 4.0 (OSI Approved :: BSD License)",
        "  - epsilon 5.0 (undeclared license)",
        "  - gamma 3.0 (MIT)",
        "Vendored license files: 2",
    ]


def test_vendored_licenses_are_listed_with_relative_titles(tmp_path, fake_site, fake_vendor):
    _, output = build(tmp_path, [fake_site], fake_vendor)
    text = output.read_text(encoding="utf-8")
    assert "### decision/LICENSE-eikos" in text
    assert "eikos MIT license" in text
    assert "### decision/d3/LICENSE-APACHE-2.0.txt" in text
    assert "Apache text" in text
    assert "print('not a license')" not in text


def test_header_points_to_agpl_license(tmp_path, fake_site, fake_vendor):
    _, output = build(tmp_path, [fake_site], fake_vendor)
    head = output.read_text(encoding="utf-8").splitlines()[:8]
    assert any("GNU AGPL v3" in line and "LICENSE" in line for line in head)


def test_python_license_is_included_when_given(tmp_path, fake_site, fake_vendor):
    python_license = tmp_path / "LICENSE.txt"
    python_license.write_text("Python PSF license text\n", encoding="utf-8")
    _, output = build(tmp_path, [fake_site], fake_vendor, python_license=python_license)
    text = output.read_text(encoding="utf-8")
    assert "\nPython\n" in text
    assert "Python PSF license text" in text


def test_same_version_in_two_site_packages_is_listed_once(tmp_path, fake_vendor):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    make_dist(first, "shared-1.0", meta("shared", "1.0"), {"LICENSE": "First\n"})
    make_dist(second, "shared-1.0", meta("shared", "1.0"), {"LICENSE": "Second\n"})
    _, output = build(tmp_path, [first, second], fake_vendor)
    text = output.read_text(encoding="utf-8")
    assert text.count("--- shared 1.0 ---") == 1
    assert "First" in text
    assert "Second" not in text


def test_different_versions_in_two_site_packages_give_two_entries(tmp_path, fake_vendor):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    make_dist(first, "shared-1.0", meta("shared", "1.0"), {"LICENSE": "One\n"})
    make_dist(second, "shared-2.0", meta("shared", "2.0"), {"LICENSE": "Two\n"})
    _, output = build(tmp_path, [first, second], fake_vendor)
    text = output.read_text(encoding="utf-8")
    assert "--- shared 1.0 ---" in text
    assert "--- shared 2.0 ---" in text
    assert "One" in text and "Two" in text


def test_missing_directory_exits_2(tmp_path, fake_site, fake_vendor):
    result, output = build(tmp_path, [tmp_path / "absent"], fake_vendor)
    assert result.returncode == 2
    assert not output.exists()
    result, output = build(tmp_path, [fake_site], tmp_path / "absent-vendor", name="other.txt")
    assert result.returncode == 2
    assert not output.exists()


def test_two_runs_give_identical_files(tmp_path, fake_site, fake_vendor):
    _, first = build(tmp_path, [fake_site], fake_vendor, name="a.txt")
    _, second = build(tmp_path, [fake_site], fake_vendor, name="b.txt")
    assert first.read_bytes() == second.read_bytes()


def test_non_utf8_bytes_are_tolerated(tmp_path, fake_vendor):
    site = tmp_path / "site"
    site.mkdir()
    make_dist(site, "latin-1.0", meta("latin", "1.0"), {"LICENSE": b"Licence \xe9t\xe9 \xff\n"})
    result, output = build(tmp_path, [site], fake_vendor)
    assert result.returncode == 0, result.stderr.decode()
    assert "Licence " in output.read_text(encoding="utf-8")
