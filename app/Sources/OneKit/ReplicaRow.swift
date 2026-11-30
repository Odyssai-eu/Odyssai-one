import Foundation

/// Une ligne de la liste des replicas, telle que la vue l'affiche. Mise en forme pure : aucun accès réseau.
public struct ReplicaRow: Sendable, Equatable, Identifiable {
    /// Ton de la pastille de statut.
    public enum Tone: Sendable, Equatable {
        case ok
        case progress
        case warning
        case error
        case idle
    }

    public var id: String
    public var name: String
    public var statusText: String
    public var tone: Tone
    /// 0…1 pendant la synchronisation quand le total est connu ; sinon nil.
    public var progress: Double?
    /// « File 2 · 31,5 tok/s » quand prêt ; « 1,2 / 2,4 Go » en synchronisation ; sinon vide.
    public var detailText: String

    public init(_ replica: ReplicaStatus) {
        id = replica.name
        name = replica.name
        if replica.status == "unreachable" {
            statusText = Copy.replicaUnreachable
            tone = .error
            progress = nil
            detailText = ""
            return
        }
        switch replica.phase {
        case "idle":
            statusText = Copy.replicaWaiting
            tone = .idle
            progress = nil
            detailText = ""
        case "syncing":
            tone = .progress
            if let done = replica.bytesDone, let total = replica.bytesTotal, total > 0 {
                let fraction = min(max(Double(done) / Double(total), 0), 1)
                progress = fraction
                statusText = Copy.syncPercent(Int((fraction * 100).rounded()))
                detailText = "\(NumberText.oneDecimal(Double(done) / 1e9)) / \(NumberText.oneDecimal(Double(total) / 1e9)) \(Copy.gigabyte)"
            } else {
                progress = nil
                statusText = Copy.replicaSyncing
                detailText = ""
            }
        case "loading":
            statusText = Copy.loading
            tone = .progress
            progress = nil
            detailText = ""
        case "ready":
            statusText = Copy.ready
            tone = .ok
            progress = nil
            var parts: [String] = []
            if let queue = replica.queue {
                parts.append(Copy.replicaQueue(queue))
            }
            if let tps = replica.tps {
                parts.append("\(NumberText.oneDecimal(tps)) tok/s")
            }
            detailText = parts.joined(separator: " · ")
        case "error":
            statusText = Self.errorStatus(replica.error)
            tone = .error
            progress = nil
            detailText = ""
        default:
            statusText = Copy.unknownState
            tone = .idle
            progress = nil
            detailText = ""
        }
    }

    /// « Erreur : <message> » ; « Erreur » seul quand le serveur n'en donne pas.
    static func errorStatus(_ error: String?) -> String {
        guard let error, !error.isEmpty else {
            return Copy.error
        }
        return Copy.errorWith(translated(error))
    }

    /// Traduction des codes d'erreur du serveur ; un texte inconnu passe tel quel.
    static func translated(_ error: String) -> String {
        switch error {
        case "model_too_large": return Copy.errModelTooLarge
        case "model_not_shareable": return Copy.errModelNotShareable
        case "unreachable": return Copy.errReplicaUnreachable
        case "load_timeout": return Copy.errLoadTimeout
        case "not_enough_disk": return Copy.errNotEnoughDisk
        default: return error
        }
    }
}
