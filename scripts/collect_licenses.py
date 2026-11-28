#!/usr/bin/env python3
"""Ecrit THIRD-PARTY-LICENSES.txt : les licences des composants tiers embarques dans l'app.

    collect_licenses.py --site-packages <dossier> [--site-packages <dossier2> ...]
        --vendor <engine/vendor> [--python-license <LICENSE du Python embarque>]
        --output <fichier>

Bibliotheque standard seulement. Code de sortie 0 ; 2 si un dossier ou fichier donne n'existe pas.
Sortie deterministe : deux executions sur les memes entrees donnent le meme fichier.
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
UNDECLARED = "licence non déclarée"
RULE = "=" * 78

PREAMBLE = """\
Odyssai-one : licences des composants tiers
===========================================

Ce fichier reprend les licences des logiciels tiers embarques dans l'app Odyssai-one
(Python, mlx, mlx-lm, mlx-vlm, transformers et leurs dependances, modules vendorises).

Odyssai-one lui-meme est distribue sous la licence GNU AGPL v3 : voir le fichier LICENSE.
Les sources et le fichier NOTICE accompagnent l'app.
"""


@dataclass(frozen=True)
class Dist:
    """Une distribution installee : nom, version, fichiers de licence trouves, licence declaree."""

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
    """Fichiers de licence a la racine du .dist-info, et sous licenses/ (recursivement)."""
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
    """Une entree par (nom, version) : un doublon entre dossiers n'est liste qu'une fois."""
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
        parts.append("Texte de licence du Python embarque non fourni.\n")
    else:
        parts.append("Python embarque (CPython 3.12).\n\n" + python_license.rstrip() + "\n")

    parts.append(section("Distributions Python"))
    for dist in dists:
        parts.append(f"--- {dist.name} {dist.version} ---\n\n")
        if dist.license_files:
            for rel, text in dist.license_files:
                parts.append(f"[fichier : {rel}]\n\n{text.rstrip()}\n\n")
        else:
            parts.append(
                f"Licence declaree : {dist.declared}\n(aucun fichier de licence dans la distribution)\n\n"
            )

    parts.append(section("Modules vendorises"))
    for rel, text in vendored:
        parts.append(f"### {rel}\n\n{text.rstrip()}\n\n")
    if not vendored:
        parts.append("Aucun fichier de licence sous engine/vendor.\n\n")

    without = [d for d in dists if not d.license_files]
    parts.append(section("Recapitulatif"))
    parts.append(f"Distributions Python : {len(dists)}\n")
    parts.append(f"Sans fichier de licence : {len(without)}\n")
    for dist in without:
        parts.append(f"  - {dist.name} {dist.version} ({dist.declared})\n")
    parts.append(f"Fichiers de licence vendorises : {len(vendored)}\n")
    return "".join(parts)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Ecrit THIRD-PARTY-LICENSES.txt.")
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
            print(f"introuvable : {path}", file=sys.stderr)
        return 2

    dists = collect_dists(args.site_packages)
    vendored = collect_vendored(args.vendor)
    python_license = read_text(args.python_license) if args.python_license is not None else None
    args.output.write_text(render(dists, vendored, python_license), encoding="utf-8")
    print(f"ecrit : {args.output} ({len(dists)} distributions, {len(vendored)} fichiers vendorises)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
