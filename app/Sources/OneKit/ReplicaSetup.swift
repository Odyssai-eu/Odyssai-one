import Foundation

/// Failure to switch to replica mode after the engine restarts.
public enum ReplicaSetupError: Error, Sendable, Equatable {
    /// `/health` did not respond within the timeout after the restart.
    case engineDidNotRestart

    /// Text displayed in the menu.
    public var message: String {
        Copy.engineDidNotRestart
    }
}

/// Single path for switching to replica mode. The server only listens on the local network if its
/// configuration says `0.0.0.0`. The API key is optional: the switch does not create one.
@MainActor
public enum ReplicaSetup {
    /// Runs, in order: publish (if not published), replica mode. If publishing changed the
    /// configuration, calls `restart`, then waits for `/health` to respond.
    /// An error at any step is propagated as-is and the following steps are not executed.
    public static func enterReplicaMode(
        client: EngineClient,
        restart: () async -> Void,
        healthTimeout: Duration = .seconds(15)
    ) async throws {
        let config = try JSONDecoder().decode(EngineConfig.self, from: try await client.get("/admin/config"))
        var changed = false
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

    /// Waits for `/health` to respond, at most `timeout`. Also used for restarts from settings.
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
