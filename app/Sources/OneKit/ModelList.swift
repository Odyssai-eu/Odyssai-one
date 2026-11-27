import Foundation

/// Une ligne de la fenêtre Modèles, déjà présentée. Aucun accès réseau.
public struct ModelRow: Sendable, Equatable, Identifiable {
    public var id: String
    /// Nom du catalogue, sinon l'id.
    public var name: String
    /// « 2,4 Go », « 350 Mo », « — ».
    public var sizeText: String
    /// « qwen3 · 4 bits » ; les parties absentes sont omises.
    public var detailText: String
    public var status: Status
    /// Installé, avec du code non approuvé.
    public var needsCodeApproval: Bool

    public enum Status: Sendable, Equatable {
        /// C'est le modèle actuellement chargé.
        case loaded
        /// Présent, chargeable.
        case installed
        /// Au catalogue, pas installé.
        case downloadable
        /// Au catalogue, ne tient pas dans la RAM.
        case tooLarge(requiredGB: Double)
        /// Téléchargement en cours ; `stateText` : « Vérification… » ou « 42 % ».
        case downloading(fraction: Double, stateText: String)
        /// Téléchargement en erreur.
        case failed(String)
    }

    public init(id: String, name: String, sizeText: String, detailText: String, status: Status,
                needsCodeApproval: Bool) {
        self.id = id
        self.name = name
        self.sizeText = sizeText
        self.detailText = detailText
        self.status = status
        self.needsCodeApproval = needsCodeApproval
    }
}

/// Fusion, filtrage et tri des modèles. Fonctions pures.
public enum ModelList {
    /// Une ligne par id. Ordre : chargé, installés, en téléchargement, téléchargeables (et échecs), trop gros ;
    /// à statut égal, par nom sans tenir compte de la casse.
    ///
    /// Visibilité : un modèle installé, le modèle chargé et un téléchargement actif apparaissent dans tous les
    /// modes ; une entrée du catalogue seulement si `modes` contient `mode`.
    public static func rows(local: [LocalModel], catalog: [CatalogModel], downloads: [DownloadStatus],
                            mode: String, loadedModel: String?, search: String) -> [ModelRow] {
        let localByID = Dictionary(local.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let catalogByID = Dictionary(catalog.map { ($0.id, $0) }, uniquingKeysWith: { first, _ in first })
        let downloadByID = Dictionary(downloads.map { ($0.id, $0) }, uniquingKeysWith: { _, last in last })
        let ids = Set(localByID.keys).union(catalogByID.keys).union(downloadByID.keys)

        var rows: [ModelRow] = []
        for id in ids {
            let installed = localByID[id]
            let entry = catalogByID[id]
            let download = downloadByID[id]
            let isLoaded = id == loadedModel
            let isDownloading = download?.isActive == true
            let inMode = entry.map { $0.modes.contains(mode) } ?? false
            guard installed != nil || inMode || isLoaded || isDownloading else {
                continue
            }
            rows.append(makeRow(id: id, installed: installed, entry: entry, download: download, loaded: isLoaded))
        }
        return sorted(rows.filter { matches($0, search: search) })
    }

    /// « 2,4 Go » (décimal : 1 Go = 1 000 000 000 octets), « 350 Mo » en dessous ; « — » si absent ou nul.
    public static func sizeText(_ bytes: Int64?) -> String {
        guard let bytes, bytes > 0 else {
            return "—"
        }
        if bytes >= 1_000_000_000 {
            return FrenchNumber.oneDecimal(Double(bytes) / 1_000_000_000) + " Go"
        }
        let megabytes = max(1, Int((Double(bytes) / 1_000_000).rounded()))
        return "\(megabytes) Mo"
    }

    /// Mémoire vive (gibioctets, comme le tableau de bord) : « 32,0 Go ».
    public static func ramText(_ bytes: Int64?) -> String {
        guard let bytes, bytes > 0 else {
            return "—"
        }
        return FrenchNumber.oneDecimal(Double(bytes) / 1_073_741_824) + " Go"
    }

    /// Gigaoctets d'une exigence de RAM du catalogue : « 8 Go », « 7,5 Go ».
    public static func gigabytesText(_ gigabytes: Double) -> String {
        FrenchNumber.atMostOneDecimal(gigabytes) + " Go"
    }

    // MARK: - Construction d'une ligne

    private static func makeRow(id: String, installed: LocalModel?, entry: CatalogModel?,
                                download: DownloadStatus?, loaded: Bool) -> ModelRow {
        let status: ModelRow.Status
        if loaded {
            status = .loaded
        } else if let download, download.isActive {
            status = .downloading(fraction: fraction(download), stateText: stateText(download))
        } else if installed != nil {
            status = .installed
        } else if let download, download.state == "error" {
            status = .failed(download.error ?? "Téléchargement en erreur")
        } else if let entry, !entry.fits {
            status = .tooLarge(requiredGB: entry.minRamGB ?? 0)
        } else {
            status = .downloadable
        }

        var parts: [String] = []
        if let family = nonEmpty(installed?.modelType) ?? nonEmpty(entry?.family) {
            parts.append(family)
        }
        if let bits = installed?.quantization?.bits {
            parts.append("\(bits) bits")
        }

        return ModelRow(
            id: id,
            name: nonEmpty(entry?.name) ?? id,
            sizeText: sizeText(installed?.sizeBytes ?? entry?.sizeBytes),
            detailText: parts.joined(separator: " · "),
            status: status,
            needsCodeApproval: installed?.customCode == true && installed?.trusted == false
        )
    }

    private static func fraction(_ download: DownloadStatus) -> Double {
        guard download.bytesTotal > 0 else {
            return 0
        }
        return min(1, max(0, Double(download.bytesDone) / Double(download.bytesTotal)))
    }

    private static func stateText(_ download: DownloadStatus) -> String {
        if download.state == "verifying" {
            return "Vérification…"
        }
        guard download.bytesTotal > 0 else {
            return "0 %"
        }
        let percent = min(100, max(0, Int(Double(download.bytesDone) * 100 / Double(download.bytesTotal))))
        return "\(percent) %"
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
        let options: String.CompareOptions = [.caseInsensitive, .diacriticInsensitive]
        return row.id.range(of: query, options: options) != nil
            || row.name.range(of: query, options: options) != nil
    }

    private static func rank(_ status: ModelRow.Status) -> Int {
        switch status {
        case .loaded: 0
        case .installed: 1
        case .downloading: 2
        case .downloadable, .failed: 3
        case .tooLarge: 4
        }
    }

    private static func sorted(_ rows: [ModelRow]) -> [ModelRow] {
        rows.sorted { lhs, rhs in
            let left = rank(lhs.status)
            let right = rank(rhs.status)
            if left != right {
                return left < right
            }
            let byName = lhs.name.localizedCaseInsensitiveCompare(rhs.name)
            if byName != .orderedSame {
                return byName == .orderedAscending
            }
            return lhs.id < rhs.id
        }
    }
}
