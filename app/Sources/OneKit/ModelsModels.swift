import Foundation

/// Quantification d'un modèle local : `{"group_size": 64, "bits": 4}`, ou `null`.
public struct Quantization: Codable, Sendable, Equatable {
    public var bits: Int?
    public var groupSize: Int?

    public init(bits: Int?, groupSize: Int?) {
        self.bits = bits
        self.groupSize = groupSize
    }

    private enum CodingKeys: String, CodingKey {
        case bits
        case groupSize = "group_size"
    }
}

/// Un modèle présent sur le disque, tel que `GET /admin/models/local` le décrit.
/// Décodage tolérant : une clé absente ou `null` prend une valeur par défaut, une clé en plus est ignorée.
public struct LocalModel: Codable, Sendable, Equatable {
    public var id: String
    public var path: String
    public var sizeBytes: Int64?
    public var modelType: String?
    public var quantization: Quantization?
    public var customCode: Bool
    /// Absent : traité comme non approuvé.
    public var trusted: Bool

    public init(id: String, path: String = "", sizeBytes: Int64? = nil, modelType: String? = nil,
                quantization: Quantization? = nil, customCode: Bool = false, trusted: Bool = false) {
        self.id = id
        self.path = path
        self.sizeBytes = sizeBytes
        self.modelType = modelType
        self.quantization = quantization
        self.customCode = customCode
        self.trusted = trusted
    }

    private enum CodingKeys: String, CodingKey {
        case id, path, quantization, trusted
        case sizeBytes = "size_bytes"
        case modelType = "model_type"
        case customCode = "custom_code"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        path = try container.decodeIfPresent(String.self, forKey: .path) ?? ""
        sizeBytes = try container.decodeIfPresent(Int64.self, forKey: .sizeBytes)
        modelType = try container.decodeIfPresent(String.self, forKey: .modelType)
        quantization = try? container.decodeIfPresent(Quantization.self, forKey: .quantization)
        customCode = try container.decodeIfPresent(Bool.self, forKey: .customCode) ?? false
        trusted = try container.decodeIfPresent(Bool.self, forKey: .trusted) ?? false
    }
}

/// Source d'une entrée du catalogue : `{"type": "hf", "repo": "…", "revision": "main"}`.
public struct CatalogSource: Codable, Sendable, Equatable {
    public var type: String?
    public var repo: String?
    public var revision: String?

    public init(type: String?, repo: String?, revision: String?) {
        self.type = type
        self.repo = repo
        self.revision = revision
    }
}

/// Une entrée du catalogue (`GET /admin/catalog`). `fits == false` : le modèle ne tient pas dans la RAM.
public struct CatalogModel: Codable, Sendable, Equatable {
    public var id: String
    public var name: String?
    public var family: String?
    public var sizeBytes: Int64?
    public var minRamGB: Double?
    public var modes: [String]
    public var source: CatalogSource?
    public var notes: String?
    public var installed: Bool
    /// Absent : considéré comme tenant dans la RAM.
    public var fits: Bool

    public init(id: String, name: String? = nil, family: String? = nil, sizeBytes: Int64? = nil,
                minRamGB: Double? = nil, modes: [String] = ["normal"], source: CatalogSource? = nil,
                notes: String? = nil, installed: Bool = false, fits: Bool = true) {
        self.id = id
        self.name = name
        self.family = family
        self.sizeBytes = sizeBytes
        self.minRamGB = minRamGB
        self.modes = modes
        self.source = source
        self.notes = notes
        self.installed = installed
        self.fits = fits
    }

    private enum CodingKeys: String, CodingKey {
        case id, name, family, modes, source, notes, installed, fits
        case sizeBytes = "size_bytes"
        case minRamGB = "min_ram_gb"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        name = try container.decodeIfPresent(String.self, forKey: .name)
        family = try container.decodeIfPresent(String.self, forKey: .family)
        sizeBytes = try container.decodeIfPresent(Int64.self, forKey: .sizeBytes)
        minRamGB = try container.decodeIfPresent(Double.self, forKey: .minRamGB)
        modes = try container.decodeIfPresent([String].self, forKey: .modes) ?? []
        source = try? container.decodeIfPresent(CatalogSource.self, forKey: .source)
        notes = try container.decodeIfPresent(String.self, forKey: .notes)
        installed = try container.decodeIfPresent(Bool.self, forKey: .installed) ?? false
        fits = try container.decodeIfPresent(Bool.self, forKey: .fits) ?? true
    }
}

/// Réponse de `GET /admin/catalog` et `POST /admin/catalog/refresh`.
public struct CatalogSnapshot: Codable, Sendable, Equatable {
    public var models: [CatalogModel]
    /// Secondes Unix, ou `nil` si le catalogue n'a jamais été lu.
    public var fetchedAt: Double?
    public var stale: Bool
    public var error: String?

    public init(models: [CatalogModel], fetchedAt: Double?, stale: Bool, error: String?) {
        self.models = models
        self.fetchedAt = fetchedAt
        self.stale = stale
        self.error = error
    }

    private enum CodingKeys: String, CodingKey {
        case models, stale, error
        case fetchedAt = "fetched_at"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        models = try container.decodeIfPresent([CatalogModel].self, forKey: .models) ?? []
        fetchedAt = try container.decodeIfPresent(Double.self, forKey: .fetchedAt)
        stale = try container.decodeIfPresent(Bool.self, forKey: .stale) ?? false
        error = try container.decodeIfPresent(String.self, forKey: .error)
    }
}

/// Un téléchargement (`GET /admin/downloads`, ou la réponse de `POST /admin/download`).
/// `state` : `verifying`, `running`, `done`, `error` ou `cancelled`.
public struct DownloadStatus: Codable, Sendable, Equatable {
    public var id: String
    public var state: String
    public var bytesDone: Int64
    public var bytesTotal: Int64
    public var error: String?

    public init(id: String, state: String, bytesDone: Int64 = 0, bytesTotal: Int64 = 0, error: String? = nil) {
        self.id = id
        self.state = state
        self.bytesDone = bytesDone
        self.bytesTotal = bytesTotal
        self.error = error
    }

    private enum CodingKeys: String, CodingKey {
        case id, state, error
        case bytesDone = "bytes_done"
        case bytesTotal = "bytes_total"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(String.self, forKey: .id)
        state = try container.decodeIfPresent(String.self, forKey: .state) ?? "error"
        bytesDone = try container.decodeIfPresent(Int64.self, forKey: .bytesDone) ?? 0
        bytesTotal = try container.decodeIfPresent(Int64.self, forKey: .bytesTotal) ?? 0
        error = try container.decodeIfPresent(String.self, forKey: .error)
    }

    /// Le téléchargement n'est pas fini : il faut continuer à le suivre.
    public var isActive: Bool {
        state == "verifying" || state == "running"
    }
}

/// Listes enveloppées, telles que le serveur les renvoie.
struct LocalModelsPage: Decodable {
    let models: [LocalModel]
}

struct DownloadsPage: Decodable {
    let downloads: [DownloadStatus]
}

/// Corps d'erreur du serveur : `{"error": {"type": …, "message": …}}`, avec des champs propres à chaque `type`.
struct ServerErrorBody: Decodable {
    struct Detail: Decodable {
        let type: String?
        let message: String?
        let files: [String]?
        let sizeBytes: Int64?
        let ramBytes: Int64?
        let neededBytes: Int64?
        let freeBytes: Int64?

        private enum CodingKeys: String, CodingKey {
            case type, message, files
            case sizeBytes = "size_bytes"
            case ramBytes = "ram_bytes"
            case neededBytes = "needed_bytes"
            case freeBytes = "free_bytes"
        }
    }

    let error: Detail?

    /// Détail d'un corps d'erreur ; `nil` si le corps n'a pas la forme attendue.
    static func detail(in body: Data) -> Detail? {
        (try? JSONDecoder().decode(ServerErrorBody.self, from: body))?.error
    }
}
