import Foundation

/// Santé du moteur, telle que le tableau de bord la présente.
public enum EngineHealth: Sendable, Equatable {
    case unreachable
    case noModel
    case loading
    case ready
    case busy
    case error
    case suspended
}

/// Présentation pure de l'état du serveur et de la mémoire. Aucun accès au réseau ni au système.
/// `state` nil signifie : serveur injoignable.
public struct Dashboard: Sendable, Equatable {
    public let state: ServerState?
    public let memory: MemoryUsage?

    public init(state: ServerState?, memory: MemoryUsage?) {
        self.state = state
        self.memory = memory
    }

    public var health: EngineHealth {
        guard let state else {
            return .unreachable
        }
        if state.server == "stopped" {
            return .suspended
        }
        switch state.runner {
        case "loading": return .loading
        case "ready": return .ready
        case "busy": return .busy
        case "error": return .error
        default: return .noModel
        }
    }

    public var statusText: String {
        switch health {
        case .unreachable: "Moteur injoignable"
        case .noModel: "Aucun modèle"
        case .loading: "Chargement…"
        case .ready: "Prêt"
        case .busy: "En cours de génération"
        case .error: "Erreur"
        case .suspended: "Service suspendu"
        }
    }

    /// Nom SF Symbol de l'icône de la barre de menus.
    public var symbolName: String {
        switch health {
        case .unreachable: "exclamationmark.triangle"
        case .noModel: "circle.hexagongrid"
        case .loading: "arrow.triangle.2.circlepath"
        case .ready: "circle.hexagongrid.fill"
        case .busy: "bolt.fill"
        case .error: "xmark.octagon"
        case .suspended: "pause.circle"
        }
    }

    public var modeText: String {
        guard let state else {
            return "—"
        }
        switch state.mode {
        case "normal": return "Normal"
        case "replica": return "Replica"
        case "decision": return "Décision"
        default: return state.mode.isEmpty ? "—" : state.mode
        }
    }

    public var modelText: String {
        guard let model = state?.model, !model.isEmpty else {
            return "aucun modèle"
        }
        return model
    }

    public var queueText: String {
        "File : \(state.map { String($0.queue) } ?? "—")"
    }

    public var tpsText: String {
        guard let tps = state?.tps else {
            return "—"
        }
        return "\(FrenchNumber.oneDecimal(tps)) tok/s"
    }

    /// « RAM 18,2 / 32 Go » ; « — » si la mémoire est inconnue. Les gibioctets servent d'unité.
    public var memoryText: String {
        guard let memory, memory.totalBytes > 0 else {
            return "—"
        }
        let gibibyte = 1_073_741_824.0
        let used = FrenchNumber.atMostOneDecimal(Double(memory.usedBytes) / gibibyte)
        let total = FrenchNumber.atMostOneDecimal(Double(memory.totalBytes) / gibibyte)
        return "RAM \(used) / \(total) Go"
    }

    public var endpointText: String {
        guard let endpoint = state?.endpoint, !endpoint.isEmpty else {
            return "—"
        }
        return endpoint
    }

    /// Message d'erreur du serveur, s'il y en a un.
    public var errorText: String? {
        guard let error = state?.error, !error.isEmpty else {
            return nil
        }
        return error
    }
}

/// Fusion des événements d'activité reçus par tranches.
public enum ActivityLog {
    /// Fusionne sans doublon de `seq`, garde les `limit` plus récents, le plus récent en premier.
    public static func merged(_ current: [ActivityEvent], with new: [ActivityEvent], limit: Int = 20) -> [ActivityEvent] {
        var bySeq: [Int: ActivityEvent] = [:]
        for event in current {
            bySeq[event.seq] = event
        }
        for event in new {
            bySeq[event.seq] = event
        }
        let newestFirst = bySeq.values.sorted { $0.seq > $1.seq }
        return Array(newestFirst.prefix(max(0, limit)))
    }

    /// Plus grand `seq` connu, ou 0 si la liste est vide.
    public static func lastSeq(_ events: [ActivityEvent]) -> Int {
        events.map(\.seq).max() ?? 0
    }
}
