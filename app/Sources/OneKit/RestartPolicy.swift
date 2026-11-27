import Foundation

/// Décide si le serveur qui vient de mourir doit être relancé. Type pur : ni horloge ni effet.
public struct RestartPolicy: Sendable, Equatable {
    /// Nombre maximal de morts tolérées dans la fenêtre, la mort courante incluse.
    public var maxRestarts: Int
    /// Largeur de la fenêtre, en secondes, qui se termine à la mort la plus récente.
    public var window: TimeInterval
    /// Délai avant la relance, en secondes.
    public var delay: TimeInterval

    public enum Decision: Sendable, Equatable {
        case restart(after: TimeInterval)
        case giveUp
    }

    public init(maxRestarts: Int = 5, window: TimeInterval = 60, delay: TimeInterval = 2) {
        self.maxRestarts = maxRestarts
        self.window = window
        self.delay = delay
    }

    /// `deaths` : dates des morts du serveur, la plus récente incluse. Rend la décision pour cette dernière mort.
    public func decide(deaths: [Date]) -> Decision {
        guard let latest = deaths.max() else {
            return .restart(after: delay)
        }
        // Bornes incluses : une mort à exactement `window` secondes de la dernière compte.
        let inWindow = deaths.filter { latest.timeIntervalSince($0) <= window }
        return inWindow.count > maxRestarts ? .giveUp : .restart(after: delay)
    }
}
