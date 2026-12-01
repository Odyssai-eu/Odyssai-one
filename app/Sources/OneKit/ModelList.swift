import Foundation

/// Une ligne de la fenêtre Modèles, déjà présentée. Aucun accès réseau.
public struct ModelRow: Sendable, Equatable, Identifiable {
    /// Id du modèle local : c'est aussi son nom affiché.
    public var id: String
    /// « 2,4 Go », « 350 Mo », « — ».
    public var sizeText: String
    /// « qwen3 · 4 bits » ; les parties absentes sont omises.
    public var detailText: String
    public var status: Status
    /// Installé, avec du code non approuvé.
    public var needsCodeApproval: Bool
    /// Modèle d'embeddings : libellé « Embeddings » dans la ligne.
    public var isEmbeddings: Bool

    public enum Status: Sendable, Equatable {
        /// C'est le modèle actuellement chargé.
        case loaded
        /// Présent dans le dossier, chargeable.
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

/// Présentation des modèles du dossier, filtrage et tri. Fonctions pures.
public enum ModelList {
    /// Une ligne par modèle local. Ordre : le modèle chargé d'abord, puis par id sans tenir compte de la casse.
    /// Un modèle d'embeddings est chargé s'il est l'embedder (`loadedEmbeddings`), un modèle de chat s'il est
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

    /// « 2,4 Go » (décimal : 1 Go = 1 000 000 000 octets), « 350 Mo » en dessous ; « — » si absent ou nul.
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

    /// Mémoire vive (gibioctets, comme le tableau de bord) : « 32,0 Go ».
    public static func ramText(_ bytes: Int64?) -> String {
        guard let bytes, bytes > 0 else {
            return "—"
        }
        return NumberText.oneDecimal(Double(bytes) / 1_073_741_824) + " " + Copy.gigabyte
    }

    // MARK: - Construction d'une ligne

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

    // MARK: - Recherche et tri

    private static func matches(_ row: ModelRow, search: String) -> Bool {
        let query = search.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !query.isEmpty else {
            return true
        }
        return row.id.range(of: query, options: [.caseInsensitive, .diacriticInsensitive]) != nil
    }

    /// Le modèle chargé en tête, puis par id sans tenir compte de la casse.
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
