import Foundation
import Observation

/// Réponse de `GET` et `POST /admin/api-key`. `api_key` est nul quand aucune clé n'existe.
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

/// Réglages du menu : lancement au démarrage du Mac (système), rechargement du dernier modèle, publication sur le
/// réseau et clé d'API (serveur). Les valeurs publiées sont celles du serveur ou du système, jamais une copie
/// optimiste. Les actions ne relisent pas l'état : c'est l'appelant qui appelle `refresh()`.
@MainActor
@Observable
public final class SettingsStore {
    /// Statut du lancement au démarrage, lu auprès du système.
    public private(set) var launchAtLogin: LoginItemStatus
    /// Rechargement du dernier modèle au lancement du serveur. Vrai par défaut, comme côté serveur.
    public private(set) var autoload = true
    /// Lot continu : le runner de conversation sert plusieurs requêtes à la fois. Faux par défaut.
    public private(set) var batch = false
    /// Le serveur écoute sur le réseau local (effectif après redémarrage).
    public private(set) var published = false
    /// Dossier des modèles, chemin absolu, tel que le serveur le rend.
    public private(set) var modelsDir: String?
    /// Clé d'API en clair ; ne doit jamais être écrite dans un log.
    public private(set) var apiKey: String?
    /// Un changement de configuration attend un redémarrage du moteur.
    public private(set) var needsRestart = false
    /// Message de la dernière action échouée ; effacé après `errorDuration`.
    public private(set) var lastError: String?
    /// Le serveur ne répond pas à la dernière lecture.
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

    // MARK: - Lecture

    /// Relit la configuration, la clé, l'état du serveur et le statut système. Un serveur injoignable ne change
    /// que `isUnreachable` : les valeurs affichées restent celles de la dernière lecture réussie.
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

    /// Enregistre ou retire le lancement au démarrage, puis relit le statut du système (pas d'optimisme).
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

    /// Change le lot continu. Le serveur refuse (409) tant qu'un modèle est chargé : le message est affiché.
    public func setBatch(_ enabled: Bool) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["batch": enabled])
            batch = config.batch
        } catch {
            showError(error)
        }
    }

    /// Change le dossier des modèles. Effet immédiat, sans redémarrage. En cas de refus, la valeur ne change pas
    /// et le message du serveur est affiché.
    public func setModelsDir(_ path: String) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["models_dir": path])
            modelsDir = config.modelsDir
        } catch {
            showError(error)
        }
    }

    /// Publie ou retire la publication. La clé d'API n'est pas requise : rien d'autre n'est envoyé.
    public func setPublished(_ enabled: Bool) async {
        do {
            let config = try await post(EngineConfig.self, "/admin/config", body: ["publish": enabled])
            published = config.published
            needsRestart = true
        } catch {
            showError(error)
        }
    }

    /// Enregistre une clé d'API collée par l'utilisateur. Le texte est rogné de ses espaces de bord ; un texte vide
    /// n'est pas envoyé. La valeur rognée devient `apiKey`. En cas d'erreur, rien ne change.
    public func setApiKey(_ key: String) async {
        let trimmed = key.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else {
            showMessage("La clé d'API ne peut pas être vide")
            return
        }
        do {
            _ = try await post(EngineConfig.self, "/admin/config", body: ["api_key": trimmed])
            apiKey = trimmed
        } catch {
            showError(error)
        }
    }

    /// Efface la clé d'API. Le serveur ne contrôle plus `/v1/*` tant qu'aucune clé n'existe.
    public func clearApiKey() async {
        do {
            _ = try await post(EngineConfig.self, "/admin/config", body: ["api_key": NSNull()])
            apiKey = nil
        } catch {
            showError(error)
        }
    }

    /// Tire une nouvelle clé d'API ; l'ancienne cesse de fonctionner aussitôt.
    public func renewApiKey() async {
        do {
            apiKey = try await post(APIKeyResponse.self, "/admin/api-key", body: [:]).apiKey
        } catch {
            showError(error)
        }
    }

    /// Redémarre le moteur, attend qu'il réponde, puis relit l'état (le drapeau de redémarrage retombe).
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

    // MARK: - Erreurs

    private func showError(_ error: Error) {
        showMessage(redact(CommandCenter.message(for: error)))
    }

    /// Un message ne doit jamais contenir la clé en clair.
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
