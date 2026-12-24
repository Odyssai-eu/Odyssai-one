#!/usr/bin/env python3
"""Writes THIRD-PARTY-LICENSES.txt: the licenses of third-party components bundled in the app.

    collect_licenses.py --site-packages <folder> [--site-packages <folder2> ...]
        --vendor <engine/vendor> [--python-license <LICENSE of the embedded Python>]
        --output <file>

Standard library only. Exit code 0; 2 if a given folder or file does not exist.
Deterministic output: two runs on the same inputs produce the same file.
"""

from __future__ import annotations

import argparse
import email
import re
import sys
from dataclasses import dataclass
from email.message import Message
from pathlib import Path

LICENSE_PREFIXES = ("LICENSE", "LICENCE", "COPYING", "NOTICE", "AUTHORS")
UNDECLARED = "undeclared license"
RULE = "=" * 78

PREAMBLE = """\
Odyssai-one: third-party component licenses
===========================================

This file reproduces the licenses of third-party software bundled in the Odyssai-one app
(Python, mlx, mlx-lm, mlx-vlm, transformers and their dependencies, vendored modules).

Odyssai-one itself is distributed under the GNU AGPL v3 license: see the LICENSE file.
The sources and the NOTICE file accompany the app.
"""


@dataclass(frozen=True)
class Dist:
    """An installed distribution: name, version, license files found, declared license."""

    name: str
    version: str
    license_files: tuple[tuple[str, str], ...]
    declared: str


def is_license_file(path: Path) -> bool:
    return path.is_file() and path.name.upper().startswith(LICENSE_PREFIXES)


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def dist_license_files(dist_info: Path) -> list[Path]:
    """License files at the root of the .dist-info, and under licenses/ (recursively)."""
    found = [p for p in dist_info.iterdir() if is_license_file(p)]
    licenses_dir = dist_info / "licenses"
    if licenses_dir.is_dir():
        found += [p for p in licenses_dir.rglob("*") if is_license_file(p)]
    return sorted(found, key=lambda p: p.relative_to(dist_info).as_posix())


def declared_license(meta: Message) -> str:
    for key in ("License-Expression", "License"):
        value = " ".join((meta.get(key) or "").split())
        if value and value.upper() != "UNKNOWN":
            return value
    classifiers = [c for c in meta.get_all("Classifier") or [] if c.startswith("License ::")]
    if classifiers:
        return "; ".join(c.split("::", 1)[1].strip() for c in classifiers)
    return UNDECLARED


def read_dist(dist_info: Path) -> Dist:
    meta_path = dist_info / "METADATA"
    meta = email.message_from_string(read_text(meta_path)) if meta_path.is_file() else Message()
    stem = dist_info.name.removesuffix(".dist-info")
    fallback_name, _, fallback_version = stem.partition("-")
    name = " ".join((meta.get("Name") or "").split()) or fallback_name
    version = " ".join((meta.get("Version") or "").split()) or fallback_version or "inconnue"
    files = tuple(
        (path.relative_to(dist_info).as_posix(), read_text(path)) for path in dist_license_files(dist_info)
    )
    return Dist(name=name, version=version, license_files=files, declared=declared_license(meta))


def collect_dists(site_packages: list[Path]) -> list[Dist]:
    """One entry per (name, version): a duplicate across folders is listed only once."""
    seen: dict[tuple[str, str], Dist] = {}
    for folder in site_packages:
        for dist_info in sorted(folder.glob("*.dist-info")):
            if not dist_info.is_dir():
                continue
            dist = read_dist(dist_info)
            seen.setdefault((normalize(dist.name), dist.version), dist)
    return sorted(seen.values(), key=lambda d: (d.name.casefold(), d.version))


def collect_vendored(vendor: Path) -> list[tuple[str, str]]:
    paths = sorted((p for p in vendor.rglob("*") if is_license_file(p)), key=lambda p: p.as_posix())
    return [(p.relative_to(vendor).as_posix(), read_text(p)) for p in paths]


def section(title: str) -> str:
    return f"\n{RULE}\n{title}\n{RULE}\n\n"


def render(dists: list[Dist], vendored: list[tuple[str, str]], python_license: str | None) -> str:
    parts = [PREAMBLE, section("Python")]
    if python_license is None:
        parts.append("License text for the bundled Python not provided.\n")
    else:
        parts.append("Bundled Python (CPython 3.12).\n\n" + python_license.rstrip() + "\n")

    parts.append(section("Python distributions"))
    for dist in dists:
        parts.append(f"--- {dist.name} {dist.version} ---\n\n")
        if dist.license_files:
            for rel, text in dist.license_files:
                parts.append(f"[file: {rel}]\n\n{text.rstrip()}\n\n")
        else:
            parts.append(f"Declared license: {dist.declared}\n(no license file in the distribution)\n\n")

    parts.append(section("Vendored modules"))
    for rel, text in vendored:
        parts.append(f"### {rel}\n\n{text.rstrip()}\n\n")
    if not vendored:
        parts.append("No license files under engine/vendor.\n\n")

    without = [d for d in dists if not d.license_files]
    parts.append(section("Summary"))
    parts.append(f"Python distributions: {len(dists)}\n")
    parts.append(f"Without license file: {len(without)}\n")
    for dist in without:
        parts.append(f"  - {dist.name} {dist.version} ({dist.declared})\n")
    parts.append(f"Vendored license files: {len(vendored)}\n")
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Writes THIRD-PARTY-LICENSES.txt.")
    parser.add_argument("--site-packages", action="append", default=[], type=Path, metavar="DOSSIER")
    parser.add_argument("--vendor", required=True, type=Path)
    parser.add_argument("--python-license", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    missing = [p for p in [*args.site_packages, args.vendor] if not p.is_dir()]
    if args.python_license is not None and not args.python_license.is_file():
        missing.append(args.python_license)
    if missing:
        for path in missing:
            print(f"not found: {path}", file=sys.stderr)
        return 2

    dists = collect_dists(args.site_packages)
    vendored = collect_vendored(args.vendor)
    python_license = read_text(args.python_license) if args.python_license is not None else None
    args.output.write_text(render(dists, vendored, python_license), encoding="utf-8")
    print(f"wrote: {args.output} ({len(dists)} distributions, {len(vendored)} vendored files)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
