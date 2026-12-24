import Foundation
import Observation

/// Response of `GET` and `POST /admin/api-key`. `api_key` is nil when no key exists.
struct APIKeyResponse: Decodable {
    let apiKey: String?

    private enum CodingKeys: String, CodingKey {
        case apiKey = "api_key"
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        apiKey = try container.decodeIfPresent(String.self, forKey: .apiKey)
    }
}

/// Menu settings: launch at Mac startup (system), reload the last model, publish on the
/// network and API key (server). Published values are those of the server or the system, never an optimistic
/// copy. Actions do not re-read state: the caller calls `refresh()`.
@MainActor
@Observable
public final class SettingsStore {
    /// Launch at login status, read from the system.
    public private(set) var launchAtLogin: LoginItemStatus
    /// Reload the last model when the server starts. True by default, as on the server side.
    public private(set) var autoload = true
    /// Continuous batching: the chat runner serves several requests at once. False by default.
    public private(set) var batch = false
    /// The server listens on the local network (effective after restart).
    public private(set) var published = false
    /// Models folder, absolute path, as returned by the server.
    public private(set) var modelsDir: String?
    /// API key in plain text; must never be written to a log.
    public private(set) var apiKey: String?
    /// A configuration change is waiting for an engine restart.
    public private(set) var needsRestart = false
    /// Message of the last failed action; cleared after `errorDuration`.
    public private(set) var lastError: String?
    /// The server does not respond to the last read.
    public private(set) var isUnreachable = false

    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let loginItem: LoginItem
    @ObservationIgnored private let restart: @Sendable () async -> Void
    @ObservationIgnored private let errorDuration: TimeInterval
    @ObservationIgnored private var errorTask: Task<Void, Never>?

    public init(
        client: EngineClient,
        loginItem: LoginItem,
        errorDuration: TimeInterval = 5,
        restart: @escaping @Sendable () async -> Void
    ) {
        self.client = client
        self.loginItem = loginItem
        self.errorDuration = errorDuration
        self.restart = restart
        launchAtLogin = loginItem.status()
    }

    // MARK: - Read

    /// Re-reads the configuration, the key, the server state and the system status. An unreachable server only changes
    /// `isUnreachable`: the displayed values remain those of the last successful read.
    public func refresh() async {
        launchAtLogin = loginItem.status()
        do {
            let config = try await get(EngineConfig.self, "/admin/config")
            let key = try await get(APIKeyResponse.self, "/admin/api-key").apiKey
            let state = try await get(ServerState.self, "/admin/state")
            autoload = config.autoload
            batch = config.batch
            published = config.published
            modelsDir = config.modelsDir
            apiKey = key
            needsRestart = state.restartRequired
            isUnreachable = false
        } catch {
            isUnreachable = true
        }
    }

    // MARK: - Actions

    /// Registers or removes launch at login, then re-reads the system status (no optimism).
    public func setLaunchAtLogin(_ enabled: Bool) {
        do {
            try loginItem.setEnabled(enabled)
        } catch {
            showError(error)
        }
        launchAtLogin = loginItem.status()
    }

    public func setAutoload(_ enabled: Bool) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["autoload": enabled])
            autoload = config.autoload
        } catch {
            showError(error)
        }
    }

    /// Change continuous batching. The server refuses (409) while a model is loaded: the message is displayed.
    public func setBatch(_ enabled: Bool) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["batch": enabled])
            batch = config.batch
        } catch {
            showError(error)
        }
    }

    /// Change the models folder. Takes effect immediately, without a restart. On refusal, the value does not change
    /// and the server message is displayed.
    public func setModelsDir(_ path: String) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["models_dir": path])
            modelsDir = config.modelsDir
        } catch {
            showError(error)
        }
    }

    /// Publishes or unpublishes. The API key is not required: nothing else is sent.
    public func setPublished(_ enabled: Bool) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["publish": enabled])
            published = config.published
            needsRestart = true
        } catch {
            showError(error)
        }
    }

    /// Saves an API key pasted by the user. The text is trimmed of surrounding whitespace; empty text
    /// is not sent. The trimmed value becomes `apiKey`. On error, nothing changes.
    public func setApiKey(_ key: String) async {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showMessage(Copy.keyEmpty)
            return
        }
        do {
            _ = try await post(EngineConfig.self, "/admin/config", body: ["api_key": trimmed])
            apiKey = trimmed
        } catch {
            showError(error)
        }
    }

    /// Clears the API key. The server no longer checks `/v1/*` as long as no key exists.
    public func clearApiKey() async {
        do {
            _ = try await post(EngineConfig.self, "/admin/config", body: ["api_key": NSNull()])
            apiKey = nil
        } catch {
            showError(error)
        }
    }

    /// Generates a new API key; the old one stops working immediately.
    public func renewApiKey() async {
        do {
            apiKey = try await post(APIKeyResponse.self, "/admin/api-key", body: [:]).apiKey
        } catch {
            showError(error)
        }
    }

    /// Restarts the engine, waits for it to respond, then re-reads the state (the restart flag clears).
    public func restartEngine() async {
        await restart()
        try? await ReplicaSetup.waitForHealth(client: client, timeout: .seconds(15))
        await refresh()
    }

    // MARK: - Transport

    private func get<T: Decodable>(_ type: T.Type, _ path: String) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.get(path))
    }

    private func post<T: Decodable>(_ type: T.Type, _ path: String, body: [String: any Sendable]) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.post(path, body: body))
    }

    // MARK: - Errors

    private func showError(_ error: Error) {
        showMessage(redact(CommandCenter.message(for: error)))
    }

    /// A message must never contain the key in plain text.
    private func redact(_ message: String) -> String {
        guard let key = apiKey, !key.isEmpty else {
            return message
        }
        return message.replacingOccurrences(of: key, with: "••••")
    }

    private func showMessage(_ message: String) {
        lastError = message
        errorTask?.cancel()
        let duration = errorDuration
        errorTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(duration))
            guard !Task.isCancelled else {
                return
            }
            self?.lastError = nil
            self?.errorTask = nil
        }
    }
}
