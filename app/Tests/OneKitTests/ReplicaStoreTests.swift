import Foundation
import Testing
import OneKit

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

private let ready = """
{"name":"mini-salon","host":"mini-salon.local","port":8686,"status":"ok","runner":"ready",
 "model":"mlx-community/Qwen3-4B-4bit","queue":0,"tps":31.5,"phase":"ready"}
"""

private let syncing = """
{"name":"mini-studio","host":"mini-studio.local","port":8686,"status":"ok","phase":"syncing",
 "bytes_done":1200000000,"bytes_total":2400000000}
"""

private let unreachable = """
{"name":"mac-atelier","host":"mac-atelier.local","port":8686,"status":"unreachable","phase":"idle"}
"""

private func json(_ text: String) -> Any {
    try! JSONSerialization.jsonObject(with: Data(text.utf8))
}

private var masterPeerJSON: [String: Any] {
    [
        "name": "mini-salon", "host": "mini-salon.local", "port": 8686,
        "txt": ["role": "master", "version": "0.1.0", "model": "", "cluster": "1a2b3c4d"],
    ]
}

@MainActor
@Suite("ReplicaStore contre un faux serveur de grappe", .serialized)
struct ReplicaStoreTests {
    @Test("en master : replicas en lignes, code d'appairage")
    func masterRowsAndPairing() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "master", cluster: "1a2b3c4d"),
            "GET /admin/replicas": .init(status: 200, body: ["replicas": [json(ready), json(syncing), json(unreachable)]]),
            "POST /admin/cluster/pairing-code": .init(status: 200, body: ["code": "12345678", "expires_at": 1795820600.0]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        store.start()
        defer { store.stop() }

        #expect(await waitUntil { store.rows.count == 3 })
        #expect(store.rows.map(\.statusText) == ["Prêt", "Synchronisation 50 %", "Injoignable"])
        #expect(store.role == "master")
        #expect(store.cluster == "1a2b3c4d")
        #expect(store.masters.isEmpty)

        await store.newPairingCode()
        #expect(store.pairing == PairingCode(code: "12345678", expiresAt: 1795820600.0))
    }

    @Test("en replica non appairé : masters ne garde que les pairs role master")
    func masterListOnlyMasters() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica"),
            "GET /admin/peers": .init(status: 200, body: ["peers": [
                masterPeerJSON,
                ["name": "mac-bureau", "host": "mac-bureau.local", "port": 8686, "txt": ["role": "replica"]],
                ["name": "mini-x", "host": "mini-x.local", "port": 8686, "txt": ["role": "master"]],
            ]]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        store.start()
        defer { store.stop() }

        #expect(await waitUntil { store.masters.count == 2 })
        #expect(store.masters.map(\.name) == ["mini-salon", "mini-x"])
        #expect(store.rows.isEmpty)
    }

    @Test("join envoie le master host:port et le code normalisé")
    func joinSendsNormalizedCode() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica"),
            "POST /admin/cluster/join": .init(status: 200, body: ["joined": true, "cluster": "1a2b3c4d"]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        let master = Peer(name: "mini-salon", host: "mini-salon.local", port: 8686)

        await store.join(master: master, code: "1234-5678")

        let join = try #require(server.requests().first { $0.path == "/admin/cluster/join" })
        #expect(join.method == "POST")
        #expect(join.body["master"] as? String == "mini-salon.local:8686")
        #expect(join.body["code"] as? String == "12345678")
        #expect(store.lastError == nil)
    }

    @Test("code invalide : erreur affichée, aucune requête d'appairage")
    func invalidCodeNoRequest() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica"),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        let master = Peer(name: "mini-salon", host: "mini-salon.local", port: 8686)

        await store.join(master: master, code: "1234567")

        #expect(store.lastError == "Le code comporte 8 chiffres")
        #expect(!server.requests().contains { $0.path == "/admin/cluster/join" })
    }

    @Test("502 du master : lastError reprend le message du serveur")
    func joinFailureShowsServerMessage() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica"),
            "POST /admin/cluster/join": .init(status: 502, body: [
                "error": ["type": "join_failed", "message": "Le master a refusé le code."],
            ]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        let master = Peer(name: "mini-salon", host: "mini-salon.local", port: 8686)

        await store.join(master: master, code: "12345678")

        #expect(store.lastError == "Le master a refusé le code.")
    }

    @Test("le message d'erreur disparaît après le délai injecté")
    func errorClearsAfterDelay() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica"),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2),
                                 pollInterval: 0.05, errorDuration: 0.1)
        await store.join(master: Peer(name: "m", host: "m.local", port: 1), code: "1")
        #expect(store.lastError != nil)
        #expect(await waitUntil { store.lastError == nil })
    }

    @Test("leave : appel du serveur, puis cluster vide")
    func leave() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica", cluster: "1a2b3c4d"),
            "POST /admin/cluster/leave": .init(status: 200, body: ["joined": false]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        await store.refresh()
        #expect(store.cluster == "1a2b3c4d")

        try server.setRoutes([
            "GET /admin/state": replicaState(role: "replica", cluster: ""),
            "POST /admin/cluster/leave": .init(status: 200, body: ["joined": false]),
            "GET /health": .init(status: 200, body: ["status": "ok"]),
        ])
        await store.leave()

        #expect(server.requests().contains { $0.method == "POST" && $0.path == "/admin/cluster/leave" })
        #expect(store.cluster == "")
    }

    @Test("setRole envoie le rôle et l'adopte")
    func setRole() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica"),
            "POST /admin/role": .init(status: 200, body: ["role": "master"]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        await store.refresh()
        #expect(store.role == "replica")

        // Une fois le rôle changé, le serveur le rapporte dans son état.
        try server.setRoutes([
            "GET /admin/state": replicaState(role: "master"),
            "POST /admin/role": .init(status: 200, body: ["role": "master"]),
        ])
        await store.setRole("master")

        let request = try #require(server.requests().first { $0.path == "/admin/role" })
        #expect(request.body["role"] as? String == "master")
        #expect(store.role == "master")
    }

    @Test("syncText : transfert en cours d'après /admin/downloads")
    func syncTextFromDownloads() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "replica", cluster: "1a2b3c4d"),
            "GET /admin/downloads": .init(status: 200, body: ["downloads": [
                ["id": "qwen", "state": "running", "bytes_done": 42, "bytes_total": 100],
            ]]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        store.start()
        defer { store.stop() }

        #expect(await waitUntil { store.syncText == "Synchronisation 42 %" })
    }

    @Test("pas de sondage hors replica : une seule lecture d'état, puis plus rien")
    func noPollingOutsideReplica() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(mode: "normal", role: ""),
            "GET /admin/replicas": .init(status: 200, body: ["replicas": []]),
            "GET /admin/peers": .init(status: 200, body: ["peers": []]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        store.start()
        defer { store.stop() }

        try await Task.sleep(for: .milliseconds(400))

        let paths = server.requests().map(\.path).filter { $0 != "/health" }
        #expect(paths == ["/admin/state"])
    }

    @Test("needsRestart suit restart_required")
    func needsRestartFollowsState() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/state": replicaState(role: "master", cluster: "1a2b3c4d", restartRequired: false),
            "GET /admin/replicas": .init(status: 200, body: ["replicas": []]),
        ])
        defer { server.stop() }
        let store = ReplicaStore(client: EngineClient(baseURL: server.baseURL, timeout: 2), pollInterval: 0.05)
        store.start()
        defer { store.stop() }

        #expect(await waitUntil { store.role == "master" })
        #expect(store.needsRestart == false)

        try server.setRoutes([
            "GET /admin/state": replicaState(role: "master", cluster: "1a2b3c4d", restartRequired: true),
            "GET /admin/replicas": .init(status: 200, body: ["replicas": []]),
        ])
        #expect(await waitUntil { store.needsRestart })
    }
}
