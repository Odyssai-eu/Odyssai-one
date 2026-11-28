import Foundation

/// Statut du lancement au démarrage du Mac, tel que le système le rapporte.
public enum LoginItemStatus: Sendable, Equatable {
    case enabled
    case disabled
    /// Enregistré, mais à autoriser dans Réglages Système.
    case requiresApproval
    /// Pas disponible : hors de l'app installée, ou app introuvable par le système.
    case unavailable
}

/// Erreur du réglage de lancement au démarrage.
public enum LoginItemError: Error, LocalizedError, Sendable, Equatable {
    /// Lancé hors bundle (`swift run`, binaire de build) : le système refuse l'enregistrement.
    case outsideApp

    public var errorDescription: String? {
        switch self {
        case .outsideApp: "Disponible seulement dans l'app installée"
        }
    }
}

/// Lancement au démarrage du Mac. L'implémentation réelle enveloppe `SMAppService` et vit dans la cible
/// `OdyssaiOne` ; `OneKit` n'en connaît que ce contrat.
public protocol LoginItem: Sendable {
    func status() -> LoginItemStatus
    func setEnabled(_ enabled: Bool) throws
}
