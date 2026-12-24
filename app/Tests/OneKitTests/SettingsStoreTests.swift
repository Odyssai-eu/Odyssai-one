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

/// Fake login item: records requests, can throw, and returns a chosen status.
private final class FakeLoginItem: LoginItem, @unchecked Sendable {
    var current: LoginItemStatus
    var requested: [Bool] = []
    var failure: Error?
    /// Status returned after a successful setting; nil: the one matching the request.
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
        "Keychain locked"
    }
}

/// Restart counter, shared with the closure (which is `@Sendable`).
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

/// Read routes of a server in normal mode: configuration, key, state.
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

/// Starts the fake server, then installs the routes via `setRoutes` (synchronous: no actor hop).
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
@Suite("Settings against a fake server", .serialized)
struct SettingsStoreTests {
    @Test("refresh fills every field")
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

    @Test("server absent: isUnreachable, values unchanged")
    func unreachable() async {
        let store = makeStore(nil)

        await store.refresh()

        #expect(store.isUnreachable)
        #expect(store.autoload)
        #expect(store.modelsDir == nil)
        #expect(store.apiKey == nil)
    }

    @Test("setLaunchAtLogin(true) calls setEnabled and reflects the returned status")
    func launchAtLoginEnables() async throws {
        let item = FakeLoginItem(.disabled)
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(item.requested == [true])
        #expect(store.launchAtLogin == .enabled)
        #expect(store.lastError == nil)
    }

    @Test("launch at startup error: lastError, system status unchanged")
    func launchAtLoginFailure() async throws {
        let item = FakeLoginItem(.disabled)
        item.failure = LoginItemError.outsideApp
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(store.launchAtLogin == .disabled)
        #expect(store.lastError == "Disponible seulement dans l'app installée")
    }

    @Test("requiresApproval returned after the request is kept as is")
    func requiresApprovalKept() async throws {
        let item = FakeLoginItem(.disabled)
        item.outcome = .requiresApproval
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(store.launchAtLogin == .requiresApproval)
    }

    @Test("setAutoload(true) sends the exact body and reflects the response")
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

    @Test("setBatch(true) sends batch and reflects the response")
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

    @Test("setBatch refused while loading (409): lastError, value unchanged")
    func batchRefusedWhileLoaded() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": .init(status: 409, body: ["error": ["type": "busy",
                "message": "a model is loaded or loading: unload it before changing this setting"]]
                as [String: Any]),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setBatch(true)

        #expect(store.lastError == "a model is loaded or loading: unload it before changing this setting")
        #expect(!store.batch)
    }

    @Test("setAutoload refused: lastError, value unchanged")
    func autoloadRefused() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("automatic loading unavailable"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setAutoload(true)

        #expect(store.lastError == "automatic loading unavailable")
        #expect(!store.autoload)
    }

    @Test("setModelsDir accepted: the body carries models_dir, the value follows the response")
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

    @Test("setModelsDir refused (400): value unchanged, server message displayed")
    func modelsDirRefused() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("This folder does not exist or is not accessible."),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()
        let before = store.modelsDir

        await store.setModelsDir("/chemin/absent")

        #expect(store.modelsDir == before)
        #expect(store.lastError == "This folder does not exist or is not accessible.")
    }

    @Test("setPublished(true) without a key: a single POST, no key created")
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

    @Test("setPublished(true) with a key already present: no new key")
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

    @Test("setPublished(false) sends publish false and requests a restart")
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

    @Test("setPublished refused: message shown, publication and restart unchanged")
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

    @Test("setApiKey sends the key trimmed of spaces and keeps it")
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

    @Test("setApiKey blank after trimming: nothing is sent, key unchanged")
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

    @Test("setApiKey refused by the server: message shown, key unchanged")
    func pasteRefused() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1").merging([
            "POST /admin/config": failure("api_key: a non-empty string, or null"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setApiKey("abc")

        #expect(store.lastError == "api_key: a non-empty string, or null")
        #expect(store.apiKey == "KEY-existante-1")
    }

    @Test("clearApiKey sends null, then apiKey is nil")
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

    @Test("clearApiKey refused: the key stays displayed, message visible")
    func clearRefused() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-existante-1").merging([
            "POST /admin/config": failure("cannot clear", status: 500),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.clearApiKey()

        #expect(store.apiKey == "KEY-existante-1")
        #expect(store.lastError == "cannot clear")
    }

    @Test("renewApiKey replaces the key")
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

    @Test("restartEngine calls the closure once, then re-reads state: needsRestart drops")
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

    @Test("lastError clears after the delay")
    func errorClears() async throws {
        let server = try await startServer(settingsRoutes().merging([
            "POST /admin/config": failure("refused"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server, errorDuration: 0.1)

        await store.setAutoload(true)
        #expect(store.lastError == "refused")

        #expect(await waitUntil { store.lastError == nil })
    }

    @Test("the key never appears in any published error")
    func keyNeverInError() async throws {
        let server = try await startServer(settingsRoutes(apiKey: "KEY-SECRET-9876").merging([
            "POST /admin/config": failure("key KEY-SECRET-9876 refused"),
        ]) { _, new in new })
        defer { server.stop() }
        let store = makeStore(server)
        await store.refresh()

        await store.setAutoload(true)

        let message = try #require(store.lastError)
        #expect(!message.contains("KEY-SECRET-9876"))
        #expect(message.contains("refused"))
    }

    @Test("launch closure error: local message, without key")
    func localErrorMessage() async throws {
        let item = FakeLoginItem(.disabled)
        item.failure = Boom()
        let store = makeStore(nil, loginItem: item)

        store.setLaunchAtLogin(true)

        #expect(store.lastError == "Keychain locked")
    }
}

/// Real engine responses (trial of 2026-11-28, `ODYSSAI_ONE_PORT=48693`), copied verbatim. The key
/// value is replaced by an example: no live key goes into the repository.
@Suite("Settings: decoding real engine responses")
struct SettingsResponseTests {
    private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
        try JSONDecoder().decode(T.self, from: Data(json.utf8))
    }

    @Test("GET /admin/config: original configuration, not published")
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

    @Test("POST /admin/config {publish: true}: host 0.0.0.0, key saved, published")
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

    @Test("GET /admin/config: continuous batching absent, false; present, its value")
    func configBatch() throws {
        let absent = try decode(EngineConfig.self, #"{"mode": "normal", "autoload": true}"#)
        #expect(absent.batch == false)
        let present = try decode(EngineConfig.self, #"{"mode": "normal", "batch": true}"#)
        #expect(present.batch)
    }

    @Test("POST /admin/config {autoload: true}: the response reflects autoload")
    func configAfterAutoload() throws {
        let config = try decode(EngineConfig.self, """
        {"mode": "normal", "model": null, "port": 8686, "host": "0.0.0.0", "autoload": true,
         "role": "replica", "api_key_set": true, "published": true}
        """)
        #expect(config.autoload)
    }

    @Test("GET /admin/api-key: null without key, string with key")
    func apiKeyShapes() throws {
        #expect(try decode(APIKeyResponse.self, #"{"api_key": null}"#).apiKey == nil)
        #expect(try decode(APIKeyResponse.self, #"{"api_key": "EXEMPLE-clé-d-api-0123456789"}"#).apiKey
                == "EXEMPLE-clé-d-api-0123456789")
    }

    @Test("GET /admin/state after publish: restart_required true")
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
