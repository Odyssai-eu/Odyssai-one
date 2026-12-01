# Session 2026-12-01 — embeddings et fiabilité du moteur

> Journée de fiabilisation d'Odyssai-one (MLX, dmg, app de barre de menu). Six commits sur `integration` : activité en direct, embedder visible et déchargeable dans l'app, lecture dns-sd corrigée, relance des réplicas, boucle d'écoute. Le travail a été piloté depuis une session Odyssai-X : un sous-agent Haiku code, je relis le diff, je relance les tests, je commite. Le ticket #62 est fermé sans correctif. Le reste est ouvert.

---

## TL;DR — Avant / Après

| Aspect | Avant | Après |
|---|---|---|
| Activité en direct | Pas de vue de l'activité dans la barre de menu ni le tableau de bord | Activité live dans la barre de menu et le tableau de bord (`0d16b96`, #59) |
| Préremplissage | Non affiché en mode drafter et batch | Préremplissage affiché avec le drafter et en mode batch (`da608db`, #59) |
| Embedder | Invisible dans l'app | Affiché, déchargeable ; `active` = actif + en attente (`60443dd`, #61) |
| Découverte dns-sd | Lignes entre minuit et 10 h mal lues | Lecture corrigée (`5cd5672`) |
| Réplicas | Une séquence en échec sur erreur de transport restait en échec | Réplica relancé (`d2f93f2`, #60) |
| Boucle d'écoute | Le thread d'écoute traitait aussi les requêtes : requêtes perdues sous forte concurrence | Le thread d'écoute n'accepte que ; un second thread lance (`20a6082`, #57) |

---

## Phase 1 — Activité et embedder dans l'app (#59, #61)

### Mode de travail
Le brief à chaque sous-agent était explicite : pas de commit, pas de push, pas de build de l'app ni du dmg, aucune machine distante touchée. Le commit et la vérification restent de mon côté.

### #59 — activité en direct
- `0d16b96` : activité live dans la barre de menu et le tableau de bord, supervisor côté moteur (`engine/one/supervisor.py`, 86 lignes ajoutées), tests `test_supervisor_activity.py`.
- `da608db` : le préremplissage s'affiche avec le drafter et en mode batch.

### #61 — l'embedder dans l'app
- `60443dd` : `_embeddings_state()` (`engine/one/app.py`) ajoute `active` = actif + en attente, lu depuis `embedder.activity`, et vaut 0 sans embedder.
- Côté app : `ServerState.Embeddings` avec décodage tolérant, `ModelList` et `ModelRow.isEmbeddings` pour afficher et décharger l'embedder.
- Deux tests ajoutés dans `engine/tests/test_embeddings.py` ; `EmbeddingsTests.swift` (173 lignes).

---

## Phase 2 — Découverte et réplicas

- `5cd5672` : la lecture des lignes `dns-sd browse` entre minuit et 10 h était fausse. Corrigé dans `engine/one/discovery.py`, avec test dans `test_discovery.py`.
- `d2f93f2` (#60) : un réplica dont la séquence échoue sur une erreur de transport est relancé (`engine/one/replicas.py`, tests dans `test_fleet.py`). Fermée.

---

## Phase 3 — Boucle d'écoute (#57)

Symptôme : des requêtes perdues sous forte concurrence. Correction `20a6082` : le thread d'écoute ne fait qu'accepter, un second thread lance le traitement. Build, installation et vérification faits, commentaire et fermeture de #57. Le résidu a été ouvert en #62, puis fermé sans correctif dans la même session. Restent ouvertes : #34, #35, #36 (en attente) et #37.

---

## Phase 4 — Nettoyage de la machine de staging

Sur `m4pro-24`, `~/odyssai-one-staging` (ancienne app 0.1.0, build 22, script de preuve) a été supprimé. Le dmg 0.1.0 reste dans `dist/` du dépôt : c'est désormais la seule copie de retour arrière en 0.1.0.

Une session demandait aussi : « corrige build_app.sh avec --system » puis « notarise et produis le dmg 0.1.1 ». Le transcript ne confirme pas l'aboutissement de la notarisation ni la production du dmg 0.1.1 : **non vérifié**.

---

## Fichiers modifiés

- `engine/one/app.py`, `engine/one/supervisor.py`, `engine/one/discovery.py`, `engine/one/replicas.py`, `engine/one/server.py`
- `engine/vendor/runner.py`, `engine/vlm/runner_vlm.py`
- `engine/tests/` : `test_embeddings.py`, `test_supervisor_activity.py`, `test_discovery.py`, `test_fleet.py`, `test_server_basic.py`, `test_runner_vlm.py`
- `app/Sources/OneKit/` : `Dashboard.swift`, `EngineModels.swift`, `ModelList.swift`, `ModelsModels.swift`, `ModelsStore.swift`, `CommandCenter.swift`, `Copy.swift`, `EngineClient.swift`
- `app/Sources/OneUI/` : `DashboardCards.swift`, `DashboardWindowView.swift`, `MenuView.swift`, `ModelsWindowView.swift`, `StatusViews.swift`
- `app/Sources/OneSnapshot/` : `Scenarios.swift`, `DashboardScenarios.swift`

## Numbers de la journée

- **Commits** : 6 sur `integration` (`5cd5672`, `0d16b96`, `da608db`, `60443dd`, `d2f93f2`, `20a6082`)
- **Issues** : #57 et #60 fermées ; #59 et #61 livrées ; #62 fermée sans correctif
- **Lignes** : `60443dd` seul : 492 insertions, 17 suppressions (20 fichiers)
- **Tests** : verts au moment de chaque commit, d'après les sessions

## TODO direct

1. Ouvrir la vérification de la notarisation et du dmg 0.1.1 (non confirmé).
2. Traiter #34, #35, #36 (en attente) et #37.
3. Surveiller la perte de requêtes sous charge après `20a6082` : #62 est fermée sans correctif, le symptôme n'est pas documenté comme résolu.

## Lessons learned

- Le brief d'un sous-agent doit dire ce qu'il ne fait pas (commit, push, build, machine distante). Il est plus sûr que la consigne seule.
- Une fermeture sans correctif (#62) doit dire pourquoi. Ici, la raison n'est pas écrite dans le transcript.
