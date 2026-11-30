import Foundation

/// Commandes que le menu peut envoyer au serveur.
public enum Command: String, Sendable, CaseIterable {
    case start, stop, cancel, unload
}

/// Règles pures : quelles commandes ont un sens dans un état donné. Aucun accès réseau.
public enum Commands {
    /// Les commandes qui ont un sens dans cet état. `state == nil` (injoignable) -> aucune.
    public static func available(for state: ServerState?) -> Set<Command> {
        guard let state else {
            return []
        }
        var result: Set<Command> = []
        if state.server == "stopped" {
            result.insert(.start)
        }
        if state.server == "running" {
            result.insert(.stop)
        }
        if state.runner == "busy" {
            result.insert(.cancel)
        }
        // Un runner en erreur doit pouvoir être déchargé.
        if ["ready", "busy", "error"].contains(state.runner) {
            result.insert(.unload)
        }
        return result
    }

    /// Le mode ne change que si aucun modèle n'est chargé ni en cours de chargement.
    public static func canChangeMode(for state: ServerState?) -> Bool {
        guard let state else {
            return false
        }
        return state.runner == "absent"
    }

    /// Le rôle ne change que si aucun modèle de chat n'est chargé ni en cours de chargement : quitter le
    /// rôle master détache les replicas, et y revenir ne leur repousse pas le modèle.
    public static func canChangeRole(for state: ServerState?) -> Bool {
        canChangeMode(for: state)
    }

    /// Le lot continu ne change que sans modèle chargé ni en cours de chargement, comme côté serveur.
    public static func canChangeBatch(for state: ServerState?) -> Bool {
        canChangeMode(for: state)
    }

    public static func path(for command: Command) -> String {
        "/admin/\(command.rawValue)"
    }

    public static func label(for command: Command) -> String {
        switch command {
        case .start: Copy.commandStart
        case .stop: Copy.commandStop
        case .cancel: Copy.cancel
        case .unload: Copy.commandUnload
        }
    }

    /// Nom SF Symbol de la commande.
    public static func symbol(for command: Command) -> String {
        switch command {
        case .start: "play.fill"
        case .stop: "pause.fill"
        case .cancel: "xmark.circle"
        case .unload: "eject.fill"
        }
    }
}
