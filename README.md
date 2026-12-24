# Odyssai-one

Moteur d'inference MLX pour Mac, livre comme une app menu bar. Chaque Mac porte le modele entier. On installe
le dmg, on choisit un mode et un modele, l'app publie un endpoint compatible OpenAI et Anthropic. Plusieurs
Macs peuvent servir le meme modele derriere une seule adresse.

Odyssai-one ne decoupe pas un modele entre plusieurs Macs. Son predecesseur OdyssAI-X le faisait ; il est
archive, et Odyssai-one le remplace.

## Installer

Il faut macOS 14 ou plus recent, sur Apple Silicon. Ouvrir le dmg signe et notarise, puis glisser l'app dans
Applications. Python, MLX, mlx-lm et mlx-vlm sont dans l'app. Seuls les moteurs externes (Splash, fermion)
s'installent a part, pour les modeles qui en ont besoin.

## Modes

| Mode | Ce que fait le Mac |
|---|---|
| normal | charge un modele et le sert |
| replica | plusieurs Macs servent le meme modele derriere un Mac master, qui leur copie le modele |
| decision | sert un modele de decision (classement, routage) |

### Replica

Activer le mode Replica sur chaque Mac, un seul en master. Le master affiche un code d'appairage de 8 chiffres,
a saisir sur les autres ; les Macs se trouvent par Bonjour sur le reseau local. Charger un modele sur le master
suffit : il l'envoie aux replicas, qui le chargent. Les clients n'appellent que l'adresse du master, qui
repartit les requetes entre les Macs prets.

## Modeles

Pas de catalogue ni de telechargement depuis Hugging Face : l'app sert les modeles presents dans un dossier.
Les modeles se posent dans `~/odyssai-one/models` (ou `<ODYSSAI_ONE_HOME>/models` si la variable est definie),
un dossier par modele ou un dossier par editeur. Le dossier se change dans les reglages, sans redemarrage ; il
est cree s'il manque. En mode replica, un Mac recoit le modele de son master, au lieu de le telecharger.

Le contenu du dossier decide du moteur, sans reglage :

| Modele | Moteur | Requetes a la fois par Mac |
|---|---|---|
| texte, format MLX | mlx-lm | 1, ou 8 avec le reglage « Lot continu » |
| lit les images, ou contient un `drafter/` | mlx-vlm | 1 |
| pris en charge par Splash, si Splash est installe (voir plus bas) | Splash (externe) | 4, ou la valeur de `splash.json` |
| Neutrino-2 | fermion (externe) | 1 |
| embeddings | processus a part, a cote du modele de conversation | |

Avec « Lot continu », mlx-lm sert aussi les modeles a images ou a drafter, sans les images ni le drafter. Un
modele que mlx-lm ne connait pas ignore ce reglage.

### Splash

Quand `splash` est installe, un modele passe par lui si sa famille est prise en charge et si son brouillon
DFlash2 est sur le disque, ou si son `splash.json` designe un modele du Hub. Sinon, il reste sur les moteurs de
l'app. `ODYSSAI_ONE_SPLASH` donne un chemin explicite au lanceur, ou `off` pour le desactiver. Un fichier `splash.json` dans le dossier du modele
regle le service, par exemple :

```json
{"model": "OWNER/REPO:VARIANT", "serve": ["--max-context", "47K"]}
```

`model` est facultatif : il designe un modele du Hub deja present dans le cache Hugging Face du Mac, servi a la
place des poids du dossier.

### Neutrino-2 (moteur fermion)

Neutrino-2 n'utilise pas le runner MLX : il est servi par le moteur externe `fermion` (paquet fermion-research).
Sur chaque Mac qui le sert :

```sh
uv tool install fermion-research
```

Verifie avec la version 0.3.29. Sans `fermion`, le chargement est refuse (`neutrino_engine_missing`).
`ODYSSAI_ONE_FERMION` donne un chemin explicite au lanceur, ou `off` pour le desactiver. Dossier attendu :

```text
neutrino-2/                              (ou editeur/neutrino-2/)
  config.json                            "model_type": "neutrino2"
  neutrino-2-mac.weights
  drafter/                               facultatif
    neutrino-2-draft-mac-v4.weights      (ou neutrino-2-draft-mac.weights)
    config.json
```

Sans brouillon, `fermion` tourne sans speculation. Une requete a la fois par Mac ; le mode lot ne s'applique
pas a Neutrino-2. Licence (Fermion Community License 1.1) : la mention exacte
`Powered by Neutrino, Fermion Research` accompagne le modele.

## API

Port 8686 par defaut. L'app n'ecoute que sur ce Mac, sauf si on active « Publier sur le reseau local » ou le
mode Replica.

| Route | Usage |
|---|---|
| `POST /v1/chat/completions` | conversation, format OpenAI |
| `POST /v1/messages` | conversation, format Anthropic |
| `POST /v1/embeddings` | embeddings |
| `POST /v1/systemone`, `POST /v1/evaluate` | mode decision |
| `GET /v1/models`, `GET /v1/status`, `GET /health` | modele servi et etat |

```sh
curl http://localhost:8686/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model": "FermionResearch/Neutrino-2", "messages": [{"role": "user", "content": "Bonjour"}]}'
```

Une cle d'API, si elle est definie, protege les routes `/v1/*`. Les routes `/admin/*` (charger, decharger,
regler) ne repondent que depuis le Mac lui-meme.

## Arborescence

| Chemin | Contenu |
|---|---|
| `engine/vendor/` | coeur moteur : runner mlx-lm, balises think, amenagements de modeles, serveur de decision. Repris d'OdyssAI-X le 2026-11-30, se corrige et se teste ici |
| `engine/one/` | code propre a Odyssai-one : superviseur du runner, serveur HTTP, replica, ponts vers Splash et fermion |
| `engine/tests/` | tests pytest, sans chargement de modele |
| `app/` | app menu bar Swift |
| `scripts/` | build de l'app, dmg, licences |

## Controles

```sh
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```

Aucun test ne charge un modele.

## Construire

```sh
scripts/build_app.sh      # dist/Odyssai-one.app
scripts/package_dmg.sh    # dmg signe et notarise
```

La version est dans `VERSION` ; le numero de build augmente a chaque construction.

## Licence

AGPL v3 : voir `LICENSE` et `NOTICE`. Les moteurs externes et les modeles gardent leurs propres licences.
