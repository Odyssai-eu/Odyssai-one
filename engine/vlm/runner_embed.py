"""Runner d'embeddings : meme protocole JSONL que les autres runners (engine/vendor/runner.py).

Lance par le second Python embarque (celui qui porte mlx-vlm et mlx-embeddings). Le superviseur le pilote
comme un runner ordinaire : meme file, meme `stop`. Une requete a la fois, dans l'ordre.

Environnement :
    RUNNER_MODEL    dossier local du modele d'embeddings (requis)

Entree (stdin), une ligne JSON par commande :
    {"cmd": "gen", "id": "...", "input": ["texte", ...]}
    {"cmd": "stop"}
    (cancel et commandes inconnues : ignorees ; ligne non JSON : ignoree)

Sortie (stdout, une ligne JSON par evenement, rien d'autre) :
    {"event": "ready", "kind": "embeddings", "dim": N}
    {"event": "done", "id": "...", "embeddings": [[float, ...], ...], "prompt_tokens": N}
    {"event": "error", "id": "...", "error": "..."}
    {"event": "bye"}

Les vecteurs sont deja poolees et normalises par la bibliotheque : aucun pooling n'est recalcule ici.
Les imports mlx sont faits dans MlxEmbeddingsBackend : ce module s'importe avec la seule bibliotheque
standard.
"""

import json
import os
import sys
from pathlib import Path

# Textes par lot passes a la bibliotheque.
BATCH = 8
# Plafond de longueur quand le modele n'en annonce pas.
MAX_LENGTH_CAP = 8192
POSITIONS_DEFAUT = 514
# Plafond du cache de tampons libres de MLX, comme dans runner_vlm.py. Chaque lot a sa propre longueur,
# donc ses propres tampons : sans plafond MLX les garde tous. Mesure 2026-12-17, bge-m3 (1,1 Go),
# 80 requetes : 15,8 Go de cache sans plafond, 3,4 Go au plus avec, meme somme des vecteurs.
CACHE_MLX_MAX = 2 * 1024**3


def serve(backend, stdin, stdout, stderr) -> int:
    """Charge le modele, annonce la dimension, puis traite les commandes une a une. Rend le code de sortie."""
    try:
        backend.load()
        dim = len(backend.embed(["ok"])[0])
    except Exception as err:
        _note(stderr, f"demarrage impossible ({type(err).__name__}) : {_une_ligne(err)}")
        return 1
    _emit(stdout, {"event": "ready", "kind": "embeddings", "dim": dim})
    for ligne in stdin:
        if not ligne.strip():
            continue
        try:
            req = json.loads(ligne)
        except ValueError:
            _note(stderr, "ligne ignoree (pas du JSON)")
            continue
        if not isinstance(req, dict):
            _note(stderr, "ligne ignoree (pas un objet JSON)")
            continue
        cmd = req.get("cmd")
        if cmd == "stop":
            _emit(stdout, {"event": "bye"})
            return 0
        if cmd == "gen":
            _generer(backend, req, stdout)
        else:
            _note(stderr, f"commande ignoree : {cmd!r}")
    return 0


def _generer(backend, req: dict, stdout) -> None:
    """Traite un `gen` : exactement un terminal, `done` ou `error`. Le processus reste vivant."""
    rid = req.get("id")
    try:
        textes = req.get("input")
        if not isinstance(textes, list) or not all(isinstance(t, str) for t in textes):
            raise ValueError("input : liste de chaines attendue")
        vecteurs = backend.embed(textes)
        tokens = backend.prompt_tokens(textes)
    except Exception as err:
        _emit(stdout, {"event": "error", "id": rid, "error": _une_ligne(err)})
        return
    _emit(stdout, {"event": "done", "id": rid, "embeddings": vecteurs, "prompt_tokens": tokens})


def _emit(stdout, event: dict) -> None:
    stdout.write(json.dumps(event) + "\n")
    stdout.flush()


def _note(stderr, message: str) -> None:
    stderr.write(f"runner_embed: {message}\n")
    stderr.flush()


def _une_ligne(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


class MlxEmbeddingsBackend:
    """Moteur mlx-embeddings : chargement du modele, vecteurs, decompte des jetons.

    Les imports mlx sont dans les methodes : le module reste importable sans mlx.
    """

    def __init__(self, dossier: str):
        self.dossier = dossier
        self.modele = None
        self.tok = None
        self.longueur_max = None

    def load(self) -> None:
        import mlx.core as mx
        from mlx_embeddings import load

        mx.set_cache_limit(CACHE_MLX_MAX)
        self.modele, self.tok = load(self.dossier)
        positions = getattr(self.modele.config, "max_position_embeddings", POSITIONS_DEFAUT)
        self.longueur_max = min(positions - 2, MAX_LENGTH_CAP)

    def embed(self, textes: list[str]) -> list[list[float]]:
        """Vecteurs (un par texte, dans l'ordre), par lots de `BATCH`."""
        import mlx.core as mx
        from mlx_embeddings import generate

        vecteurs: list[list[float]] = []
        for debut in range(0, len(textes), BATCH):
            lot = textes[debut : debut + BATCH]
            out = generate(self.modele, self.tok, lot, max_length=self.longueur_max)
            vecteurs.extend(mx.astype(out.text_embeds, mx.float32).tolist())
        return vecteurs

    def prompt_tokens(self, textes: list[str]) -> int:
        """Somme des jetons reels de chaque texte, avec le tokenizer rendu par `load`."""
        encode = self.tok.encode if hasattr(self.tok, "encode") else self.tok._tokenizer.encode
        return sum(len(encode(texte)) for texte in textes)


def main() -> int:
    modele = os.environ.get("RUNNER_MODEL", "")
    if not modele:
        sys.stderr.write("runner_embed: RUNNER_MODEL absent (dossier local du modele requis)\n")
        return 2
    if not Path(modele).is_dir():
        sys.stderr.write(f"runner_embed: RUNNER_MODEL n'est pas un dossier : {modele}\n")
        return 2
    # stdout est reserve au protocole : le descripteur 1 part vers stderr.
    protocole = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(MlxEmbeddingsBackend(modele), sys.stdin, protocole, sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
