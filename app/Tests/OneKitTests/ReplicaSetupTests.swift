import Foundation
import Testing
import OneKit

private func config(apiKeySet: Bool, published: Bool) -> ReplicaTestServer.Route {
    .init(status: 200, body: [
        "mode": "normal", "host": published ? "0.0.0.0" : "127.0.0.1", "port": 8686, "autoload": false,
        "model": NSNull(), "api_key_set": apiKeySet, "published": published,
    ] as [String: Any])
}

private func modeOK() -> ReplicaTestServer.Route {
    .init(status: 200, body: ["mode": "replica"])
}

private func publishOK() -> ReplicaTestServer.Route {
    .init(status: 200, body: ["published": true])
}

@MainActor
@Suite("Passage en mode replica : séquence", .serialized)
struct ReplicaSetupTests {
    @Test("sans publication : publication, mode, puis un seul redémarrage, sans créer de clé")
    func fullSequence() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/config": config(apiKeySet: false, published: false),
            "POST /admin/config": publishOK(),
            "POST /admin/mode": modeOK(),
        ])
        defer { server.stop() }
        var restarts = 0

        try await ReplicaSetup.enterReplicaMode(client: EngineClient(baseURL: server.baseURL, timeout: 2)) {
            restarts += 1
        }

        #expect(server.requestLines() == [
            "GET /admin/config",
            "POST /admin/config",
            "POST /admin/mode",
        ])
        let publish = try #require(server.requests().first { $0.path == "/admin/config" && $0.method == "POST" })
        #expect(publish.body["publish"] as? Bool == true)
        let mode = try #require(server.requests().first { $0.path == "/admin/mode" })
        #expect(mode.body["mode"] as? String == "replica")
        #expect(restarts == 1)
    }

    @Test("publié sans clé : seulement le mode, aucune clé créée, pas de redémarrage")
    func publishedWithoutKey() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/config": config(apiKeySet: false, published: true),
            "POST /admin/mode": modeOK(),
        ])
        defer { server.stop() }
        var restarts = 0

        try await ReplicaSetup.enterReplicaMode(client: EngineClient(baseURL: server.baseURL, timeout: 2)) {
            restarts += 1
        }

        #expect(server.requestLines() == ["GET /admin/config", "POST /admin/mode"])
        #expect(restarts == 0)
    }

    @Test("déjà publié avec clé : seulement le mode, pas de redémarrage")
    func alreadyPublished() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/config": config(apiKeySet: true, published: true),
            "POST /admin/mode": modeOK(),
        ])
        defer { server.stop() }
        var restarts = 0

        try await ReplicaSetup.enterReplicaMode(client: EngineClient(baseURL: server.baseURL, timeout: 2)) {
            restarts += 1
        }

        #expect(server.requestLines() == ["GET /admin/config", "POST /admin/mode"])
        #expect(restarts == 0)
    }

    @Test("le mode refuse (409) : erreur remontée, pas de redémarrage si rien n'a changé")
    func modeRefused() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/config": config(apiKeySet: true, published: true),
            "POST /admin/mode": .init(status: 409, body: ["error": ["type": "busy", "message": "Un modèle est chargé."]]),
        ])
        defer { server.stop() }
        var restarts = 0

        do {
            try await ReplicaSetup.enterReplicaMode(client: EngineClient(baseURL: server.baseURL, timeout: 2)) {
                restarts += 1
            }
            Issue.record("une erreur était attendue")
        } catch let error as EngineClientError {
            guard case .http(let status, _, let message, _) = error else {
                Issue.record("EngineClientError.http attendu")
                return
            }
            #expect(status == 409)
            #expect(message == "Un modèle est chargé.")
        }
        #expect(restarts == 0)
    }

    @Test("échec de la publication : le mode n'est pas envoyé")
    func publishFailureStopsSequence() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/config": config(apiKeySet: true, published: false),
            "POST /admin/config": .init(status: 400, body: ["error": ["type": "invalid_request_error", "message": "clé d'API requise"]]),
            "POST /admin/mode": modeOK(),
        ])
        defer { server.stop() }
        var restarts = 0

        do {
            try await ReplicaSetup.enterReplicaMode(client: EngineClient(baseURL: server.baseURL, timeout: 2)) {
                restarts += 1
            }
            Issue.record("une erreur était attendue")
        } catch let error as EngineClientError {
            guard case .http(let status, _, _, _) = error else {
                Issue.record("EngineClientError.http attendu")
                return
            }
            #expect(status == 400)
        }

        #expect(!server.requestLines().contains("POST /admin/mode"))
        #expect(restarts == 0)
    }

    @Test("moteur qui ne répond plus après redémarrage : engineDidNotRestart")
    func healthTimeout() async throws {
        let server = try await ReplicaTestServer.start(routes: [
            "GET /admin/config": config(apiKeySet: false, published: false),
            "POST /admin/config": publishOK(),
            "POST /admin/mode": modeOK(),
            "GET /health": .init(status: 503, body: ["error": "down"]),
        ])
        defer { server.stop() }
        var restarts = 0

        do {
            try await ReplicaSetup.enterReplicaMode(
                client: EngineClient(baseURL: server.baseURL, timeout: 1),
                restart: { restarts += 1 },
                healthTimeout: .milliseconds(300)
            )
            Issue.record("une erreur était attendue")
        } catch let error as ReplicaSetupError {
            #expect(error == .engineDidNotRestart)
        }
        #expect(restarts == 1)
    }
}
