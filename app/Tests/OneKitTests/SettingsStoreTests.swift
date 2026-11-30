import Foundation
import Testing
@testable import OneKit

@MainActor
private func waitUntil(timeout: Duration = .seconds(5), _ condition: () -> Bool) async -> Bool {
    let deadline = ContinuousClock.now + timeout
    while !condition() {
        if ContinuousClock.now >= deadline {
            return false
        }
        try? await Task.sleep(for: .milliseconds(10))
    }
    return true
}

/// Lancement au démarrage factice : enregistre les demandes, peut lever, et rend un statut choisi.
private final class FakeLoginItem: LoginItem, @unchecked Sendable {
    var current: LoginItemStatus
    var requested: [Bool] = []
    var failure: Error?
    /// Statut rendu après un réglage réussi ; nil : celui qui correspond à la demande.
    var outcome: LoginItemStatus?

    init(_ current: LoginItemStatus) {
        self.current = current
    }

    func status() -> LoginItemStatus {
        current
    }

    func setEnabled(_ enabled: Bool) throws {
        requested.append(enabled)
        if let failure {
            throw failure
        }
        current = outcome ?? (enabled ? .enabled : .disabled)
    }
}

private struct Boom: LocalizedError {
    var errorDescription: String? {
        "Trousseau verrouillé"
    }
}

/// Compteur de redémarrages, partagé avec la fermeture (qui est `@Sendable`).
private final class RestartProbe: @unchecked Sendable {
    var count = 0
    var server: ReplicaTestServer?
}

private func configBody(autoload: Bool = false, published: Bool = false, apiKeySet: Bool = false,
                        modelsDir: String = "/Users/test/models", batch: Bool = false) -> [String: Any] {
    [
        "mode": "normal", "host": published ? "0.0.0.0" : "127.0.0.1", "port": 8686,
        "autoload": autoload, "model": NSNull(), "api_key_set": apiKeySet, "published": published,
        "models_dir": modelsDir, "batch": batch,
    ]
}

/// Routes de lecture d'un serveur en mode normal : configuration, clé, état.
private func settingsRoutes(
    autoload: Bool = false,
    published: Bool = false,
    apiKey: String? = nil,
    restartRequired: Bool = false
) -> [String: ReplicaTestServer.Route] {
    let keyValue: Any = apiKey ?? NSNull()
    return [
        "GET /admin/config": .init(status: 200, body: configBody(
            autoload: autoload, published: published, apiKeySet: apiKey != nil
        )),
        "GET /admin/api-key": .init(status: 200, body: ["api_key": keyValue] as [String: Any]),
        "GET /admin/state": replicaState(mode: "normal", role: "", restartRequired: restartRequired),
    ]
}

private func failure(_ message: String, status: Int = 400) -> ReplicaTestServer.Route {
    .init(status: status, body: ["error": ["type": "invalid_request_error", "message": message]] as [String: Any])
}

/// Démarre le faux serveur, puis installe les routes par `setRoutes` (synchrone : pas de passage entre acteurs).
@MainActor
private func startServer(_ routes: [String: ReplicaTestServer.Route]) async throws -> ReplicaTestServer {
    let server = try await ReplicaTestServer.start(routes: [:])
    try server.setRoutes(routes)
    return server
}

@MainActor
private func makeStore(
    _ server: ReplicaTestServer?,
    loginItem: LoginItem = FakeLoginItem(.disabled),
    errorDuration: TimeInterval = 5,
    restart: @escaping @Sendable () async -> Void = {}
) -> SettingsStore {
    let url = server?.baseURL ?? URL(string: "http://127.0.0.1:1")!
    return SettingsStore(
        client: EngineClient(baseURL: url, timeout: 2),
        loginItem: loginItem,
        errorDuration: errorDuration,
        restart: restart
    )
}

@MainActor
@Suite("Réglages contre un faux serveur", .serialized)
struct SettingsStoreTests {
    @Test("refresh remplit tous les champs")
    func refreshFillsEverything() async throws {
        let server = try await startServer(settingsRoutes(
            autoload: true, published: true, apiKey: "KEY-abcdefgh-1234", restartRequired: true
        ))
        defer { server.stop() }
        let store = makeStore(server, loginItem: FakeLoginItem(.enabled))

        await store.refresh()

        #expect(store.autoload)
        #expect(store.published)
        #expect(store.modelsDir == "/Users/test/models")
        #expect(store.apiKey == "KEY-abcdefgh-1234")
        #expect(store.needsRestart)
        #expect(store.launchAtLogin == .enabled)
        #expect(!store.isUnreachable)
    }

    @Test("serveur absent : isUnreachable, valeurs inchangées")
    func unreachable() async {
        let store = makeStore(nil)

        await store.refresh()

        #expect(store.isUnreachable)
        #expect(store.autoload)
        #expect(store.modelsDir == nil)
        #expect(store.apiKey == nil)
    }

    @Test("setLaunchAtLogin(true) appelle setEnabled et reflète le statut rendu")
    func launchAtLoginEnables() async throws {
        let item = FakeLoginItem(.disabled)
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(item.requested == [true])
        #expect(store.launchAtLogin == .enabled)
        #expect(store.lastError == nil)
    }

    @Test("erreur du lancement au démarrage : lastError, statut système inchangé")
    func launchAtLoginFailure() async throws {
        let item = FakeLoginItem(.disabled)
        item.failure = LoginItemError.outsideApp
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(store.launchAtLogin == .disabled)
        #expect(store.lastError == "Disponible seulement dans l'app installée")
    }

    @Test("requiresApproval rendu après la demande est conservé tel quel")
    func requiresApprovalKept() async throws {
        let item = FakeLoginItem(.disabled)
        item.outcome = .requiresApproval
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(store.launchAtLogin == .requiresApproval)
    }

    @Test("setAutoload(true) envoie le corps exact et reflète la réponse")
    func autoloadSendsAndReflects() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 200, body: configBody(autoload: true)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)

        await store.setAutoload(true)

        let last = try #require(server.requests().last)
        #expect(last.line == "POST /admin/config")
        #expect(last.body["autoload"] as? Bool == true)
        #expect(store.autoload)
        #expect(store.lastError == nil)
    }

    @Test("setBatch(true) envoie batch et reflète la réponse")
    func batchSendsAndReflects() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 200, body: configBody(batch: true)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()
        #expect(!store.batch)

        await store.setBatch(true)

        let last = try #require(server.requests().last)
        #expect(last.line == "POST /admin/config")
        #expect(last.body["batch"] as? Bool == true)
        #expect(store.batch)
        #expect(store.lastError == nil)
    }

    @Test("setBatch refusé pendant un chargement (409) : lastError, valeur inchangée")
    func batchRefusedWhileLoaded() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 409, body: ["error": ["type": "busy",
                "message": "un modèle est chargé ou en cours de chargement : le décharger avant de changer ce réglage"]]
                as [String: Any]),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setBatch(true)

        #expect(store.lastError == "un modèle est chargé ou en cours de chargement : le décharger avant de changer ce réglage")
        #expect(!store.batch)
    }

    @Test("setAutoload refusé : lastError, valeur inchangée")
    func autoloadRefused() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("chargement automatique indisponible"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setAutoload(true)

        #expect(store.lastError == "chargement automatique indisponible")
        #expect(!store.autoload)
    }

    @Test("setModelsDir accepté : le corps porte models_dir, la valeur suit la réponse")
    func modelsDirAccepted() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 200, body: configBody(modelsDir: "/Volumes/Modeles")),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setModelsDir("/Volumes/Modeles")

        let last = try #require(server.requests().last)
        #expect(last.line == "POST /admin/config")
        #expect(last.body["models_dir"] as? String == "/Volumes/Modeles")
        #expect(store.modelsDir == "/Volumes/Modeles")
        #expect(store.lastError == nil)
    }

    @Test("setModelsDir refusé (400) : valeur inchangée, message du serveur affiché")
    func modelsDirRefused() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("Ce dossier n'existe pas ou n'est pas accessible."),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()
        let before = store.modelsDir

        await store.setModelsDir("/chemin/absent")

        #expect(store.modelsDir == before)
        #expect(store.lastError == "Ce dossier n'existe pas ou n'est pas accessible.")
    }

    @Test("setPublished(true) sans clé : un seul POST, aucune clé créée")
    func publishWithoutKeySendsOnlyPublish() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 200, body: configBody(published: true)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)

        await store.setPublished(true)

        #expect(server.requestLines() == ["POST /admin/config"])
        #expect(server.requests().last?.body["publish"] as? Bool == true)
        #expect(server.requests().last?.body.keys.sorted() == ["publish"])
        #expect(store.apiKey == nil)
        #expect(store.published)
        #expect(store.needsRestart)
        #expect(store.lastError == nil)
    }

    @Test("setPublished(true) avec une clé déjà présente : pas de nouvelle clé")
    func publishWithKeyKeepsKey() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1").merging([
            "POST /admin/api-key": .init(status: 200, body: ["api_key": "KEY-autre-22222"] as [String: Any]),
            "POST /admin/config": .init(status: 200, body: configBody(published: true)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()
        let before = server.requestLines().count

        await store.setPublished(true)

        #expect(Array(server.requestLines().dropFirst(before)) == ["POST /admin/config"])
        #expect(store.apiKey == "KEY-existante-1")
    }

    @Test("setPublished(false) envoie publish false et demande un redémarrage")
    func unpublish() async throws {
        let server = try await startServer(settingsRoutes(published: true).merging([
            "POST /admin/config": .init(status: 200, body: configBody(published: false)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)

        await store.setPublished(false)

        #expect(server.requests().last?.body["publish"] as? Bool == false)
        #expect(!store.published)
        #expect(store.needsRestart)
    }

    @Test("setPublished refusé : message affiché, publication et redémarrage inchangés")
    func publishRefused() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("publication impossible", status: 500),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)

        await store.setPublished(true)

        #expect(store.lastError == "publication impossible")
        #expect(!store.published)
        #expect(!store.needsRestart)
    }

    @Test("setApiKey envoie la clé rognée de ses espaces et la retient")
    func pasteSendsTrimmedKey() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 200, body: configBody(apiKeySet: true)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)

        await store.setApiKey("  abc  ")

        let last = try #require(server.requests().last)
        #expect(last.line == "POST /admin/config")
        #expect(last.body["api_key"] as? String == "abc")
        #expect(store.apiKey == "abc")
        #expect(store.lastError == nil)
    }

    @Test("setApiKey vide après rognage : rien n'est envoyé, clé inchangée")
    func pasteBlankSendsNothing() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1"))
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()
        let before = server.requestLines().count

        await store.setApiKey("   ")

        #expect(server.requestLines().count == before)
        #expect(store.apiKey == "KEY-existante-1")
        #expect(store.lastError == "La clé d'API ne peut pas être vide")
    }

    @Test("setApiKey refusé par le serveur : message affiché, clé inchangée")
    func pasteRefused() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1").merging([
            "POST /admin/config": failure("api_key : une chaîne non vide, ou null"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setApiKey("abc")

        #expect(store.lastError == "api_key : une chaîne non vide, ou null")
        #expect(store.apiKey == "KEY-existante-1")
    }

    @Test("clearApiKey envoie null, puis apiKey est nil")
    func clearSendsNull() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1").merging([
            "POST /admin/config": .init(status: 200, body: configBody(apiKeySet: false)),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.clearApiKey()

        let last = try #require(server.requests().last)
        #expect(last.line == "POST /admin/config")
        #expect(last.body["api_key"] is NSNull)
        #expect(store.apiKey == nil)
        #expect(store.lastError == nil)
    }

    @Test("clearApiKey refusé : la clé reste affichée, message visible")
    func clearRefused() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1").merging([
            "POST /admin/config": failure("effacement impossible", status: 500),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.clearApiKey()

        #expect(store.apiKey == "KEY-existante-1")
        #expect(store.lastError == "effacement impossible")
    }

    @Test("renewApiKey remplace la clé")
    func renewReplacesKey() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-ancienne-1").merging([
            "POST /admin/api-key": .init(status: 200, body: ["api_key": "KEY-nouvelle-2"] as [String: Any]),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.renewApiKey()

        #expect(store.apiKey == "KEY-nouvelle-2")
    }

    @Test("restartEngine appelle la fermeture une fois, puis relit l'état : needsRestart retombe")
    func restartEngineReadsState() async throws {
        let probe = RestartProbe()
        let server = try await startServer(settingsRoutes(restartRequired: true))
        defer { server.stop() }
        probe.server = server
        let store = makeStore(server, restart: {
            probe.count += 1
            try? probe.server?.setRoutes(settingsRoutes(restartRequired: false))
        })
        await store.refresh()
        #expect(store.needsRestart)

        await store.restartEngine()

        #expect(probe.count == 1)
        #expect(!store.needsRestart)
        #expect(server.requestLines().suffix(1) == ["GET /admin/state"])
    }

    @Test("lastError s'efface après le délai")
    func errorClears() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("refusé"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server, errorDuration: 0.1)

        await store.setAutoload(true)
        #expect(store.lastError == "refusé")

        #expect(await waitUntil { store.lastError == nil })
    }

    @Test("la clé n'apparaît dans aucune erreur publiée")
    func keyNeverInError() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-SECRET-9876").merging([
            "POST /admin/config": failure("clé KEY-SECRET-9876 refusée"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setAutoload(true)

        let message = try #require(store.lastError)
        #expect(!message.contains("KEY-SECRET-9876"))
        #expect(message.contains("refusée"))
    }

    @Test("erreur de la fermeture de lancement : message local, sans clé")
    func localErrorMessage() async throws {
        let item = FakeLoginItem(.disabled)
        item.failure = Boom()
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(store.lastError == "Trousseau verrouillé")
    }
}

/// Réponses réelles du moteur (essai du 2026-11-28, `ODYSSAI_ONE_PORT=48693`), copiées telles quelles. La valeur
/// de la clé est remplacée par un exemple : aucune clé vivante ne va dans le dépôt.
@Suite("Réglages : décodage des réponses réelles du moteur")
struct SettingsResponseTests {
    private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    @Test("GET /admin/config : configuration d'origine, sans publication")
    func configAtStart() throws {
        let config = try decode(EngineConfig.self, """
        {"mode": "normal", "model": null, "port": 8686, "host": "127.0.0.1", "autoload": false,
         "models_dir": "/var/folders/T/tmp.K4B26Cgoyi/models", "catalog_url": "https://example.invalid/models.json",
         "role": "replica", "api_key_set": false, "published": false}
        """)
        #expect(config == EngineConfig(mode: "normal", host: "127.0.0.1", port: 8686, autoload: false,
                                       apiKeySet: false, published: false,
                                       modelsDir: "/var/folders/T/tmp.K4B26Cgoyi/models"))
    }

    @Test("POST /admin/config {publish: true} : hôte 0.0.0.0, clé enregistrée, publié")
    func configAfterPublish() throws {
        let config = try decode(EngineConfig.self, """
        {"mode": "normal", "model": null, "port": 8686, "host": "0.0.0.0", "autoload": false,
         "models_dir": "/var/folders/T/tmp.K4B26Cgoyi/models", "role": "replica",
         "api_key_set": true, "published": true}
        """)
        #expect(config.host == "0.0.0.0")
        #expect(config.apiKeySet)
        #expect(config.published)
        #expect(!config.autoload)
    }

    @Test("GET /admin/config : lot continu absent, faux ; présent, sa valeur")
    func configBatch() throws {
        let absent = try decode(EngineConfig.self, #"{"mode": "normal", "autoload": true}"#)
        #expect(absent.batch == false)
        let present = try decode(EngineConfig.self, #"{"mode": "normal", "batch": true}"#)
        #expect(present.batch)
    }

    @Test("POST /admin/config {autoload: true} : la réponse reflète autoload")
    func configAfterAutoload() throws {
        let config = try decode(EngineConfig.self, """
        {"mode": "normal", "model": null, "port": 8686, "host": "0.0.0.0", "autoload": true,
         "role": "replica", "api_key_set": true, "published": true}
        """)
        #expect(config.autoload)
    }

    @Test("GET /admin/api-key : null sans clé, chaîne avec clé")
    func apiKeyShapes() throws {
        #expect(try decode(APIKeyResponse.self, #"{"api_key": null}"#).apiKey == nil)
        #expect(try decode(APIKeyResponse.self, #"{"api_key": "EXEMPLE-clé-d-api-0123456789"}"#).apiKey
                == "EXEMPLE-clé-d-api-0123456789")
    }

    @Test("GET /admin/state après publication : restart_required vrai")
    func stateNeedsRestart() throws {
        let state = try decode(ServerState.self, """
        {"version": "0.1.0", "mode": "normal", "server": "running", "runner": "absent", "kind": null,
         "model": null, "queue": 0, "tps": null, "error": null, "restart_required": true,
         "endpoint": "http://127.0.0.1:48693/v1", "cluster": "", "role": "replica", "targets": []}
        """)
        #expect(state.restartRequired)
        #expect(state.mode == "normal")
    }
}
