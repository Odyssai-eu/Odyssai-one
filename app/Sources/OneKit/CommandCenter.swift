import Foundation
import Observation

/// Envoie les commandes du menu au serveur et tient l'erreur affichée. Après une commande réussie,
/// demande au tableau de bord un rafraîchissement immédiat.
@MainActor
@Observable
public final class CommandCenter {
    /// Message de la dernière commande échouée ; effacé après `errorDuration` ou à la commande réussie suivante.
    public private(set) var lastError: String?
    /// Commande en cours d'envoi ; les boutons sont désactivés pendant ce temps.
    public private(set) var inFlight: Command?
    /// Vrai pendant un changement de mode en cours.
    public private(set) var modeInFlight = false
    /// Vrai pendant le déchargement du modèle d'embeddings.
    public private(set) var embeddingsInFlight = false

    /// Une commande, un changement de mode ou un déchargement d'embeddings est en cours.
    public var isBusy: Bool { inFlight != nil || modeInFlight || embeddingsInFlight }

    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let dashboard: DashboardModel
    @ObservationIgnored private let errorDuration: TimeInterval
    @ObservationIgnored private var errorTask: Task<Void, Never>?

    public init(client: EngineClient, dashboard: DashboardModel, errorDuration: TimeInterval = 5) {
        self.client = client
        self.dashboard = dashboard
        self.errorDuration = errorDuration
    }

    public func perform(_ command: Command) async {
        guard !isBusy else {
            return
        }
        inFlight = command
        defer { inFlight = nil }
        do {
            try await client.run(command)
            await succeeded()
        } catch {
            failed(error)
        }
    }

    public func setMode(_ mode: String) async {
        guard !isBusy else {
            return
        }
        modeInFlight = true
        defer { modeInFlight = false }
        do {
            try await client.setMode(mode)
            await succeeded()
        } catch {
            failed(error)
        }
    }

    /// Décharge le modèle d'embeddings ; le modèle de chat ne bouge pas.
    public func unloadEmbeddings() async {
        guard !isBusy else {
            return
        }
        embeddingsInFlight = true
        defer { embeddingsInFlight = false }
        do {
            try await client.unload(kind: "embeddings")
            await succeeded()
        } catch {
            failed(error)
        }
    }

    private func succeeded() async {
        errorTask?.cancel()
        errorTask = nil
        lastError = nil
        await dashboard.refreshNow()
    }

    private func failed(_ error: Error) {
        lastError = Self.message(for: error)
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

    /// Message du serveur pour une erreur HTTP ; « Moteur injoignable » pour une erreur de transport.
    public static func message(for error: Error) -> String {
        if let error = error as? EngineClientError, case .http(let status, _, let message, _) = error {
            return message ?? Copy.httpError(status)
        }
        if let error = error as? ReplicaSetupError {
            return error.message
        }
        if error is URLError {
            return Copy.engineUnreachable
        }
        return error.localizedDescription
    }
}
