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

## Arborescence

| Chemin | Contenu |
|---|---|
| `engine/vendor/` | coeur moteur copie d'OdyssAI-X (`scripts/sync_core.py`), jamais modifie a la main |
| `engine/one/` | code propre a Odyssai-one : superviseur du runner, serveur HTTP, catalogue, replica |
| `engine/tests/` | tests pytest, sans chargement de modele |
| `app/` | app menu bar Swift |
| `scripts/` | vendorisation, build de l'app, dmg |

## Controles

```sh
uv sync --group dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -q
```
