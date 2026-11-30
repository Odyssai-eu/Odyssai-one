# Odyssai-one

Moteur d'inference MLX pour **un seul Mac**, livre comme une app menu bar. On installe le dmg, on choisit
un mode et un modele, l'app publie un endpoint compatible OpenAI et Anthropic.

Le frere distribue (tensor et pipeline parallel, JACCL, RDMA) est OdyssAI-X. Odyssai-one n'en reprend
que le chemin single-node.

## Modes

| Mode | Ce que fait le Mac |
|---|---|
| normal | charge un modele et le sert |
| replica | plusieurs Macs servent le meme modele derriere un Mac master, qui leur copie le modele |
| decision | sert un modele de decision (classement, routage) |

## Modeles

Pas de catalogue ni de telechargement depuis Hugging Face : l'app sert les modeles presents dans un dossier.
Les modeles se posent dans `~/odyssai-one/models` (ou `<ODYSSAI_ONE_HOME>/models` si la variable est definie),
un dossier par modele ou un dossier par editeur. Le dossier se change dans les reglages, sans redemarrage ; il
est cree s'il manque. En mode replica, un Mac recoit le modele de son master, au lieu de le telecharger.

## Arborescence

| Chemin | Contenu |
|---|---|
| `engine/vendor/` | coeur moteur : runner mlx-lm, balises think, amenagements de modeles, serveur de decision. Repris d'OdyssAI-X le 2026-11-30, se corrige et se teste ici |
| `engine/one/` | code propre a Odyssai-one : superviseur du runner, serveur HTTP, replica |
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
