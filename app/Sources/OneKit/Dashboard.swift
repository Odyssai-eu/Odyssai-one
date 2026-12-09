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
        case .unreachable: Copy.engineUnreachable
        case .noModel: Copy.noModel
        case .loading: Copy.loading
        case .ready: Copy.ready
        case .busy: Copy.busy
        case .error: Copy.error
        case .suspended: Copy.suspended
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
        case "normal": return Copy.modeNormal
        case "replica": return Copy.modeReplica
        case "decision": return Copy.modeDecision
        default: return state.mode.isEmpty ? "—" : state.mode
        }
    }

    public var modelText: String {
        guard let model = state?.model, !model.isEmpty else {
            return Copy.noModelLowercase
        }
        return model
    }

    /// « DRAFT OK » quand le modèle chargé tourne avec son drafter, suivi du genre s'il est connu ; nil sinon.
    public var draftText: String? {
        guard let state, state.model != nil, let kind = state.drafterKind,
              state.runner == "ready" || state.runner == "busy"
        else {
            return nil
        }
        return kind.isEmpty ? Copy.draftOK : "\(Copy.draftOK) · \(kind)"
    }

    /// Nombre de requêtes en file, seul ; « — » si le serveur est injoignable.
    public var queueValue: String {
        state.map { String($0.queue) } ?? "—"
    }

    public var queueText: String {
        Copy.queueText(queueValue)
    }

    public var tpsText: String {
        guard let tps = state?.tps else {
            return "—"
        }
        return "\(NumberText.oneDecimal(tps)) tok/s"
    }

    /// Activité du runner de conversation ; le bloc de repos sans état.
    public var activity: ServerState.Activity {
        state?.activity ?? .rest
    }

    /// Vrai pendant qu'au moins une requête tourne sur ce Mac.
    public var isRunning: Bool {
        activity.active > 0
    }

    /// « En cours · 3 requêtes », pour le titre d'état du menu.
    public var runningTitle: String {
        Copy.runningRequests(activity.active)
    }

    /// « 1 240 / 3 000 jetons » ; nil quand aucune requête active ne préremplit.
    /// Sans avancement connu (runner mlx-vlm), la taille du prompt seule : « 3 000 jetons ».
    public var prefillText: String? {
        guard let prefill = activity.prefill, prefill.total > 0 else {
            return nil
        }
        if prefill.done == 0 {
            return Copy.generatedTokens(prefill.total, NumberText.grouped(prefill.total))
        }
        return Copy.prefillValue(NumberText.grouped(prefill.done), NumberText.grouped(prefill.total))
    }

    /// « 412 jetons · 48,2 tok/s » ; nil sans jeton généré. Le débit n'apparaît que lorsqu'il est connu.
    public var generationText: String? {
        guard activity.decodeTokens > 0 else {
            return nil
        }
        let tokens = Copy.generatedTokens(activity.decodeTokens, NumberText.grouped(activity.decodeTokens))
        guard let tps = activity.tps, tps > 0 else {
            return tokens
        }
        return "\(tokens) · \(NumberText.oneDecimal(tps)) tok/s"
    }

    /// Requêtes en file sur ce Mac, ou nil quand la file est vide.
    public var waitingText: String? {
        activity.waiting > 0 ? String(activity.waiting) : nil
    }

    /// « 8 requêtes dans la grappe » : somme des files de chaque cible. Nil sans cible, hors d'un master.
    public var clusterRequestsText: String? {
        guard let targets = state?.targets, !targets.isEmpty else {
            return nil
        }
        return Copy.requestsInCluster(targets.reduce(0) { $0 + $1.queue })
    }

    /// Débit de la tuile : l'instantané pendant une génération, le dernier débit sinon.
    public var throughputText: String {
        if activity.decodeTokens > 0, let tps = activity.tps {
            return "\(NumberText.oneDecimal(tps)) tok/s"
        }
        return tpsText
    }

    private var hasMemory: Bool {
        guard let memory else {
            return false
        }
        return memory.totalBytes > 0
    }

    /// « 18,2 / 32 Go », seul ; « — » si la mémoire est inconnue. Les gibioctets servent d'unité.
    public var memoryValue: String {
        guard let memory, hasMemory else {
            return "—"
        }
        let gibibyte = 1_073_741_824.0
        let used = NumberText.atMostOneDecimal(Double(memory.usedBytes) / gibibyte)
        let total = NumberText.atMostOneDecimal(Double(memory.totalBytes) / gibibyte)
        return "\(used) / \(total) \(Copy.gigabyte)"
    }

    /// « RAM 18,2 / 32 Go » ; « — » si la mémoire est inconnue.
    public var memoryText: String {
        hasMemory ? "\(Copy.ram) \(memoryValue)" : "—"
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

    // MARK: - Modèle d'embeddings

    /// Le modèle d'embeddings, nil quand le serveur n'en rend pas.
    public var embeddings: ServerState.Embeddings? {
        state?.embeddings
    }

    /// Nom du modèle d'embeddings, « — » sans modèle.
    public var embeddingsName: String {
        guard let model = embeddings?.model, !model.isEmpty else {
            return "—"
        }
        return model
    }

    /// Chargement, prêt, en cours, erreur ; « État inconnu » pour un autre état.
    public var embeddingsStateText: String {
        switch embeddings?.state ?? "" {
        case "loading": Copy.loading
        case "ready": Copy.ready
        case "busy": Copy.busy
        case "error": Copy.error
        default: Copy.unknownState
        }
    }

    /// Message d'erreur du modèle d'embeddings, s'il y en a un.
    public var embeddingsErrorText: String? {
        guard let error = embeddings?.error, !error.isEmpty else {
            return nil
        }
        return error
    }

    /// Requêtes en cours sur le modèle d'embeddings (actives et en file), en nombre.
    public var embeddingsRunningText: String {
        String(embeddings?.active ?? 0)
    }

    /// Décharger est possible quand un modèle d'embeddings est chargé et ne charge pas.
    public var canUnloadEmbeddings: Bool {
        guard let embeddings else {
            return false
        }
        return embeddings.model != nil && embeddings.state != "loading"
    }

    /// « bge-m3 · Prêt » pour le menu ; nil sans modèle d'embeddings.
    public var embeddingsSummaryText: String? {
        guard embeddings != nil else {
            return nil
        }
        return "\(embeddingsName) · \(embeddingsStateText)"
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
