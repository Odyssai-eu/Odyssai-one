import Foundation

/// A row of the Models window, already presented. No network access.
public struct ModelRow: Sendable, Equatable, Identifiable {
    /// Local model id: it is also its display name.
    public var id: String
    /// "2.4 GB", "350 MB", "—".
    public var sizeText: String
    /// "qwen3 · 4 bits"; missing parts are omitted.
    public var detailText: String
    public var status: Status
    /// Installed, with unapproved code.
    public var needsCodeApproval: Bool
    /// Embeddings model: "Embeddings" label in the row.
    public var isEmbeddings: Bool

    public enum Status: Sendable, Equatable {
        /// This is the currently loaded model.
        case loaded
        /// Present in the folder, loadable.
        case installed
    }

    public init(
        id: String,
        sizeText: String,
        detailText: String,
        status: Status,
        needsCodeApproval: Bool,
        isEmbeddings: Bool = false
    ) {
        self.id = id
        self.sizeText = sizeText
        self.detailText = detailText
        self.status = status
        self.needsCodeApproval = needsCodeApproval
        self.isEmbeddings = isEmbeddings
    }
}

/// Presentation of the models in the folder, filtering and sorting. Pure functions.
public enum ModelList {
    /// One row per local model. Order: the loaded model first, then by id ignoring case.
    /// An embeddings model is loaded if it is the embedder (`loadedEmbeddings`), a chat model if it is
    /// `loadedModel`.
    public static func rows(
        local: [LocalModel],
        loadedModel: String?,
        loadedEmbeddings: String? = nil,
        search: String
    ) -> [ModelRow] {
        let rows = local.map { model in
            let loaded = model.kind == "embeddings" ? model.id == loadedEmbeddings : model.id == loadedModel
            return makeRow(model, loaded: loaded)
        }
        return sorted(rows.filter { matches($0, search: search) })
    }

    /// "2.4 GB" (decimal: 1 GB = 1 000 000 000 bytes), "350 MB" below; "—" if missing or zero.
    public static func sizeText(_ bytes: Int64?) -> String {
        guard let bytes, bytes > 0 else {
            return "—"
        }
        if bytes >= 1_000_000_000 {
            return NumberText.oneDecimal(Double(bytes) / 1_000_000_000) + " " + Copy.gigabyte
        }
        let megabytes = max(1, Int((Double(bytes) / 1_000_000).rounded()))
        return "\(megabytes) " + Copy.megabyte
    }

    /// RAM (gibibytes, like the dashboard): "32.0 GB".
    public static func ramText(_ bytes: Int64?) -> String {
        guard let bytes, bytes > 0 else {
            return "—"
        }
        return NumberText.oneDecimal(Double(bytes) / 1_073_741_824) + " " + Copy.gigabyte
    }

    // MARK: - Building a row

    private static func makeRow(_ model: LocalModel, loaded: Bool) -> ModelRow {
        var parts: [String] = []
        if let family = nonEmpty(model.modelType) {
            parts.append(family)
        }
        if let bits = model.quantization?.bits {
            parts.append("\(bits) bits")
        }

        return ModelRow(
            id: model.id,
            sizeText: sizeText(model.sizeBytes),
            detailText: parts.joined(separator: " · "),
            status: loaded ? .loaded : .installed,
            needsCodeApproval: model.customCode && !model.trusted,
            isEmbeddings: model.kind == "embeddings"
        )
    }

    private static func nonEmpty(_ value: String?) -> String? {
        guard let value, !value.isEmpty else {
            return nil
        }
        return value
    }

    // MARK: - Search and sort

    private static func matches(_ row: ModelRow, search: String) -> Bool {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else {
            return true
        }
        return row.id.range(of: query, options: [.caseInsensitive, .diacriticInsensitive]) != nil
    }

    /// The loaded model first, then by id ignoring case.
    private static func sorted(_ rows: [ModelRow]) -> [ModelRow] {
        rows.sorted { lhs, rhs in
            let lhsLoaded = lhs.status == .loaded
            if lhsLoaded != (rhs.status == .loaded) {
                return lhsLoaded
            }
            let byName = lhs.id.localizedCaseInsensitiveCompare(rhs.id)
            if byName != .orderedSame {
                return byName == .orderedAscending
            }
            return lhs.id < rhs.id
        }
    }
}
