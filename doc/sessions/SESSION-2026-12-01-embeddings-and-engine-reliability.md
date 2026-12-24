# Session 2026-12-01 — embeddings and engine reliability

> Day of reliability work on Odyssai-one (MLX, dmg, menu bar app). Six commits on `integration`: live activity, embedder visible and unloadable in the app, fixed dns-sd parsing, replica restart, listen loop. The work was driven from an Odyssai-X session: a Haiku sub-agent codes, I review the diff, I rerun the tests, I commit. Ticket #62 is closed without a fix. The rest is open.

---

## TL;DR — Before / After

| Aspect | Before | After |
|---|---|---|
| Live activity | No activity view in the menu bar or the dashboard | Live activity in the menu bar and the dashboard (`0d16b96`, #59) |
| Prefill | Not shown in drafter and batch mode | Prefill shown with the drafter and in batch mode (`da608db`, #59) |
| Embedder | Invisible in the app | Shown, unloadable; `active` = active + pending (`60443dd`, #61) |
| dns-sd discovery | Lines between midnight and 10 h misread | Parsing fixed (`5cd5672`) |
| Replicas | A sequence failing on a transport error stayed failed | Replica restarted (`d2f93f2`, #60) |
| Listen loop | The listen thread also handled requests: requests lost under heavy concurrency | The listen thread only accepts; a second thread dispatches (`20a6082`, #57) |

---

## Phase 1 — Activity and embedder in the app (#59, #61)

### Working mode
The brief to each sub-agent was explicit: no commit, no push, no build of the app or the dmg, no remote machine touched. Commit and verification stay on my side.

### #59 — live activity
- `0d16b96`: live activity in the menu bar and the dashboard, supervisor on the engine side (`engine/one/supervisor.py`, 86 lines added), tests `test_supervisor_activity.py`.
- `da608db`: prefill is shown with the drafter and in batch mode.

### #61 — the embedder in the app
- `60443dd`: `_embeddings_state()` (`engine/one/app.py`) adds `active` = active + pending, read from `embedder.activity`, and is 0 without an embedder.
- App side: `ServerState.Embeddings` with tolerant decoding, `ModelList` and `ModelRow.isEmbeddings` to show and unload the embedder.
- Two tests added in `engine/tests/test_embeddings.py`; `EmbeddingsTests.swift` (173 lines).

---

## Phase 2 — Discovery and replicas

- `5cd5672`: parsing `dns-sd browse` lines between midnight and 10 h was wrong. Fixed in `engine/one/discovery.py`, with a test in `test_discovery.py`.
- `d2f93f2` (#60): a replica whose sequence fails on a transport error is restarted (`engine/one/replicas.py`, tests in `test_fleet.py`). Closed.

---

## Phase 3 — Listen loop (#57)

Symptom: requests lost under heavy concurrency. Fix `20a6082`: the listen thread only accepts, a second thread dispatches processing. Build, install and verification done, comment and closing of #57. The leftover was opened as #62, then closed without a fix in the same session. Still open: #34, #35, #36 (pending) and #37.

---

## Phase 4 — Cleanup of the staging machine

On `m4pro-24`, `~/odyssai-one-staging` (old app 0.1.0, build 22, proof script) was deleted. The 0.1.0 dmg remains in the repo's `dist/`: it is now the only rollback copy in 0.1.0.

A session also asked: "fix build_app.sh with --system" then "notarize and produce the 0.1.1 dmg". The transcript does not confirm that notarization completed or that the 0.1.1 dmg was produced: **unverified**.

---

## Modified files

- `engine/one/app.py`, `engine/one/supervisor.py`, `engine/one/discovery.py`, `engine/one/replicas.py`, `engine/one/server.py`
- `engine/vendor/runner.py`, `engine/vlm/runner_vlm.py`
- `engine/tests/` : `test_embeddings.py`, `test_supervisor_activity.py`, `test_discovery.py`, `test_fleet.py`, `test_server_basic.py`, `test_runner_vlm.py`
- `app/Sources/OneKit/` : `Dashboard.swift`, `EngineModels.swift`, `ModelList.swift`, `ModelsModels.swift`, `ModelsStore.swift`, `CommandCenter.swift`, `Copy.swift`, `EngineClient.swift`
- `app/Sources/OneUI/` : `DashboardCards.swift`, `DashboardWindowView.swift`, `MenuView.swift`, `ModelsWindowView.swift`, `StatusViews.swift`
- `app/Sources/OneSnapshot/` : `Scenarios.swift`, `DashboardScenarios.swift`

## Numbers for the day

- **Commits**: 6 on `integration` (`5cd5672`, `0d16b96`, `da608db`, `60443dd`, `d2f93f2`, `20a6082`)
- **Issues**: #57 and #60 closed; #59 and #61 delivered; #62 closed without a fix
- **Lines**: `60443dd` alone: 492 insertions, 17 deletions (20 files)
- **Tests**: green at the time of each commit, according to the sessions

## Direct TODO

1. Open the verification of notarization and the 0.1.1 dmg (unconfirmed).
2. Handle #34, #35, #36 (pending) and #37.
3. Watch for request loss under load after `20a6082`: #62 is closed without a fix, the symptom is not documented as resolved.

## Lessons learned

- A sub-agent's brief must state what it does not do (commit, push, build, remote machine). It is safer than the instruction alone.
- A closure without a fix (#62) must say why. Here, the reason is not written in the transcript.
