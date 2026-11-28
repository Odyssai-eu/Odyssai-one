import Foundation

/// Échec du passage en mode replica après le redémarrage du moteur.
public enum ReplicaSetupError: Error, Sendable, Equatable {
    /// `/health` n'a pas répondu dans le délai après le redémarrage.
    case engineDidNotRestart

    /// Texte affiché dans le menu.
    public var message: String {
        "Le moteur ne répond pas après le redémarrage"
    }
}

/// Chemin unique pour passer en mode replica. Le serveur n'écoute sur le réseau local que si sa
/// configuration dit `0.0.0.0`, et une clé d'API doit exister avant toute publication.
@MainActor
public enum ReplicaSetup {
    /// Enchaîne, dans l'ordre : clé d'API (si absente), publication (si non publié), mode replica. Si l'une des
    /// deux premières étapes a changé la configuration, appelle `restart`, puis attend que `/health` réponde.
    /// Une erreur à une étape est remontée telle quelle et les étapes suivantes ne sont pas exécutées.
    public static func enterReplicaMode(
        client: EngineClient,
        restart: () async -> Void,
        healthTimeout: Duration = .seconds(15)
    ) async throws {
        let config = try JSONDecoder().decode(EngineConfig.self, from: try await client.get("/admin/config"))
        var changed = false
        if !config.apiKeySet {
            _ = try await client.post("/admin/api-key", body: [:])
            changed = true
        }
        if !config.published {
            _ = try await client.post("/admin/config", body: ["publish": true])
            changed = true
        }
        _ = try await client.post("/admin/mode", body: ["mode": "replica"])
        guard changed else {
            return
        }
        await restart()
        try await waitForHealth(client: client, timeout: healthTimeout)
    }

    /// Attend que `/health` réponde, au plus `timeout`. Sert aussi au redémarrage depuis les réglages.
    static func waitForHealth(client: EngineClient, timeout: Duration) async throws {
        let deadline = ContinuousClock.now + timeout
        while true {
            if (try? await client.get("/health")) != nil {
                return
            }
            if ContinuousClock.now >= deadline {
                throw ReplicaSetupError.engineDidNotRestart
            }
            try await Task.sleep(for: .milliseconds(200))
        }
    }
}
