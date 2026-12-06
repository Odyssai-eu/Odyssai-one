"""Compteur de jetons du noeud : depuis le dernier chargement de modele, et total depuis toujours.

Le total (`odo`) vit dans un fichier a cote de la configuration : il survit aux rechargements, aux
redemarrages et aux mises a jour. Bibliotheque standard.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

FILE_NAME = "tokens.json"


def _count(value) -> int:
    """Un nombre de jetons lu d'un evenement ou d'un fichier : entier positif, sinon 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return 0
    return int(value)


class TokenMeter:
    """Jetons entres (`in`) et sortis (`out`). `path` None : rien n'est lu ni ecrit sur disque."""

    def __init__(self, path: Path | None = None):
        self.path = path
        self._lock = threading.Lock()
        self._load = {"in": 0, "out": 0}
        self._odo = self._read()

    def _read(self) -> dict:
        if self.path is None:
            return {"in": 0, "out": 0}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            return {"in": _count(data["in"]), "out": _count(data["out"])}
        except FileNotFoundError:
            return {"in": 0, "out": 0}
        except (OSError, ValueError, KeyError, TypeError):
            # Fichier illisible : mis de cote plutot qu'ecrase, le total repart de zero.
            try:
                os.replace(self.path, self.path.with_suffix(".json.illisible"))
            except OSError:
                pass
            return {"in": 0, "out": 0}

    def _write(self) -> None:
        """Ecrit le total, par fichier temporaire puis remplacement. Appele sous `_lock`."""
        if self.path is None:
            return
        tmp = self.path.with_suffix(".json.tmp")
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp.write_text(json.dumps(self._odo), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            # Disque plein ou dossier en lecture seule : le compteur en memoire reste juste.
            pass

    def add(self, tokens_in=0, tokens_out=0) -> None:
        tokens_in, tokens_out = _count(tokens_in), _count(tokens_out)
        if not tokens_in and not tokens_out:
            return
        with self._lock:
            for counter in (self._load, self._odo):
                counter["in"] += tokens_in
                counter["out"] += tokens_out
            self._write()

    def count_done(self, event: dict) -> None:
        """Compte l'evenement `done` d'un runner : `prompt_tokens` entres, `ntoks` sortis."""
        self.add(event.get("prompt_tokens"), event.get("ntoks"))

    def count_usage(self, usage) -> None:
        """Compte le bloc `usage` d'une reponse de decision (`input_tokens`, `output_tokens`)."""
        if isinstance(usage, dict):
            self.add(usage.get("input_tokens"), usage.get("output_tokens"))

    def reset_load(self) -> None:
        """Un modele vient d'etre charge : le compteur « depuis le chargement » repart de zero."""
        with self._lock:
            self._load = {"in": 0, "out": 0}

    def state(self) -> dict:
        with self._lock:
            return {"since_load": dict(self._load), "odo": dict(self._odo)}
