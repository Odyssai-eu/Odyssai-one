import Foundation

/// Engine health, as presented by the dashboard.
public enum EngineHealth: Sendable, Equatable {
    case unreachable
    case noModel
    case loading
    case ready
    case busy
    case error
    case suspended
}

/// Pure presentation of server state and memory. No network or system access.
/// `state` nil means: server unreachable.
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

/// SF Symbol name of the menu bar icon.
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

/// "DRAFT OK" when the loaded model runs with its drafter, followed by the kind if known; nil otherwise.
    public var draftText: String? {
        guard let state, state.model != nil, let kind = state.drafterKind,
              state.runner == "ready" || state.runner == "busy"
        else {
            return nil
        }
        return kind.isEmpty ? Copy.draftOK : "\(Copy.draftOK) · \(kind)"
    }

/// Number of queued requests, alone; "—" if the server is unreachable.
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

    /// Credit required by the license of the loaded model, word for word and never translated; nil otherwise.
    public var attributionText: String? {
        guard let state, state.model != nil, let text = state.attribution, !text.isEmpty else {
            return nil
        }
        return text
    }

    /// Conversation runner activity; the idle block is stateless.
    public var activity: ServerState.Activity {
        state?.activity ?? .rest
    }

    /// True while at least one request is running on this Mac.
    public var isRunning: Bool {
        activity.active > 0
    }

    /// "Running · 3 requests", for the menu status title.
    public var runningTitle: String {
        Copy.runningRequests(activity.active)
    }

    /// "1 240 / 3 000 tokens"; nil when no active request is prefilling.
    /// Without known progress (mlx-vlm runner), the prompt size alone: "3 000 tokens".
    public var prefillText: String? {
        guard let prefill = activity.prefill, prefill.total > 0 else {
            return nil
        }
        if prefill.done == 0 {
            return Copy.generatedTokens(prefill.total, NumberText.grouped(prefill.total))
        }
        return Copy.prefillValue(NumberText.grouped(prefill.done), NumberText.grouped(prefill.total))
    }

    /// "412 tokens · 48.2 tok/s"; nil without generated tokens. Throughput only appears when known.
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

    /// Requests queued on this Mac, or nil when the queue is empty.
    public var waitingText: String? {
        activity.waiting > 0 ? String(activity.waiting) : nil
    }

    /// "8 requests in the cluster": sum of each target's queues. Nil without targets, outside a master.
    public var clusterRequestsText: String? {
        guard let targets = state?.targets, !targets.isEmpty else {
            return nil
        }
        return Copy.requestsInCluster(targets.reduce(0) { $0 + $1.queue })
    }

    /// Tile throughput: the snapshot during a generation, the last throughput otherwise.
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

    /// "18.2 / 32 GB", alone; "—" if memory is unknown. Gibibytes are used as the unit.
    public var memoryValue: String {
        guard let memory, hasMemory else {
            return "—"
        }
        let gibibyte = 1_073_741_824.0
        let used = NumberText.atMostOneDecimal(Double(memory.usedBytes) / gibibyte)
        let total = NumberText.atMostOneDecimal(Double(memory.totalBytes) / gibibyte)
        return "\(used) / \(total) \(Copy.gigabyte)"
    }

    /// "RAM 18.2 / 32 GB"; "—" if memory is unknown.
    public var memoryText: String {
        hasMemory ? "\(Copy.ram) \(memoryValue)" : "—"
    }

    public var endpointText: String {
        guard let endpoint = state?.endpoint, !endpoint.isEmpty else {
            return "—"
        }
        return endpoint
    }

    /// Server error message, if any.
    public var errorText: String? {
        guard let error = state?.error, !error.isEmpty else {
            return nil
        }
        return error
    }

    // MARK: - Embeddings model

    /// The embeddings model, nil when the server does not report one.
    public var embeddings: ServerState.Embeddings? {
        state?.embeddings
    }

    /// Embeddings model name, "—" without a model.
    public var embeddingsName: String {
        guard let model = embeddings?.model, !model.isEmpty else {
            return "—"
        }
        return model
    }

    /// Loading, ready, busy, error; "Unknown state" for any other state.
    public var embeddingsStateText: String {
        switch embeddings?.state ?? "" {
        case "loading": Copy.loading
        case "ready": Copy.ready
        case "busy": Copy.busy
        case "error": Copy.error
        default: Copy.unknownState
        }
    }

    /// Embeddings model error message, if any.
    public var embeddingsErrorText: String? {
        guard let error = embeddings?.error, !error.isEmpty else {
            return nil
        }
        return error
    }

    /// Running requests on the embeddings model (active and queued), as a number.
    public var embeddingsRunningText: String {
        String(embeddings?.active ?? 0)
    }

    /// Unloading is possible when an embeddings model is loaded and not loading.
    public var canUnloadEmbeddings: Bool {
        guard let embeddings else {
            return false
        }
        return embeddings.model != nil && embeddings.state != "loading"
    }

    /// "bge-m3 · Ready" for the menu; nil without an embeddings model.
    public var embeddingsSummaryText: String? {
        guard embeddings != nil else {
            return nil
        }
        return "\(embeddingsName) · \(embeddingsStateText)"
    }
}

/// Merging of activity events received in chunks.
public enum ActivityLog {
    /// Merges without duplicate `seq`, keeps the `limit` most recent, most recent first.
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

    /// Highest known `seq`, or 0 if the list is empty.
    public static func lastSeq(_ events: [ActivityEvent]) -> Int {
        events.map(\.seq).max() ?? 0
    }
}
