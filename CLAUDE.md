# CLAUDE.md — Odyssai-one

Moteur MLX Python single-node en app menu bar macOS, distribue en dmg signe Developer ID et notarise a des
utilisateurs externes. Trois modes : normal, replica, decision.

## Architecture (decidee le 2026-11-27, panel a 3 + trois probes)

Quatre processus au plus sur un Mac (le dernier est optionnel) :

1. **L'app Swift** (`app/`) : menu bar, lance et surveille le serveur, ne fait aucune inference.
2. **Le serveur** (`engine/one/`) : Python, bibliotheque standard seule pour le HTTP (pas de FastAPI,
   pas de pydantic). Traduit HTTP en JSONL pour le runner, filtre les balises think, tient l'etat.
3. **Le runner** : charge le modele, genere. Un seul vit a la fois, deux runners possibles :
   `engine/vendor/runner.py` (mlx-lm, premier Python, `MLX_WORLD_SIZE=1`) par defaut, et
   `engine/vlm/runner_vlm.py` (mlx-vlm, second Python `ODYSSAI_ONE_PYTHON_MLXVLM`) pour un modele dont le
   dossier contient `drafter/config.json`. Regle : un drafter est une propriete du modele, sans reglage
   de chargement ni table d'association.
4. **Le processus d'embeddings** (au plus un, optionnel) : `engine/vlm/runner_embed.py`, lance par le
   second Python (celui de mlx-vlm), meme protocole JSONL et meme superviseur que le runner. Un modele
   d'embeddings se reconnait a `modules.json` ou a `1_Pooling/config.json` (`models.is_embeddings`) ; il
   reste local (jamais propage aux replicas, jamais relaye) ; le controle de taille porte sur la somme du
   modele de chat et du modele d'embeddings charges.

Faits mesures (Qwen3-0.6B-4bit, MacBook M5) : le runner tourne seul sans orchestrateur ; il rend les
tool calls parses dans l'evenement `done` et laisse passer les balises think brutes dans les tokens ;
il coute environ 290 Mo au-dessus des poids. Un Python autonome + mlx se signe en hardened runtime sans
entitlement.

## Regles

- **`engine/vendor/` est du code d'Odyssai-one.** Il contient le runner mlx-lm (`runner.py`), la table
  des balises think (`think.py`), les amenagements de modeles (`mlx_models/`, `patches/`) et le serveur
  de decision (`decision/`). Il se corrige ici et se teste ici. Origine : repris d'OdyssAI-X@2ce345f le
  2026-11-30 ; le depot d'origine est fige depuis, il n'y a plus de synchronisation.
  `think.py` est un fichier source, plus un fichier genere. `engine/one/` n'ecrit aucune table de
  balises. Le dossier reste exclu de ruff (`extend-exclude` dans `pyproject.toml`) : reformater
  5 000 lignes noierait l'historique.
- **Pas de distribue.** Ni tensor/pipeline parallel, ni JACCL, ni RDMA, ni SSH entre machines.
- **Le serveur n'importe ni mlx ni transformers.** Seul le runner les charge : la RAM hors poids reste
  celle du runner.
- **Le runner sert une requete a la fois** par defaut (`RUNNER_BATCH=0`) ; le serveur met les requetes en file. Avec le reglage `batch` (« Lot continu », faux par defaut) le runner mlx-lm en mene 8 de front (`RUNNER_BATCH=1`), sans drafter ; le master impose son mode aux replicas.
- **Aucun test ne charge un modele.** Les tests pilotent un faux runner qui parle le meme JSONL.
- **Pas de Rust.** Mesure faite, il n'apporte rien ici.
- Version dans `VERSION`, visible dans l'app ; build selon le skill `build`.
- Commits Conventional Commits, pas d'emoji, pas de ligne Co-Authored-By.
- Difficulte en points Fibonacci, jamais en temps.

## Protocole du runner

Entree, une ligne JSON par commande :
`{"cmd":"gen","id":"…","messages":[…],"tools":[…],"max_tokens":N}`, `{"cmd":"stop"}`.

Sortie : `{"event":"ready",…}`, `{"event":"token","id":"…","text":"…"}`, `{"event":"progress",…}`,
`{"event":"done","id":"…","finish_reason":"…","tool_calls":[…],"ntoks":N,"prompt_tokens":N,"tps":F}`,
`{"event":"bye"}`. Le detail est dans l'en-tete de `engine/vendor/runner.py`.
