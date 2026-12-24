import Foundation

/// Quantization of a local model: `{"group_size": 64, "bits": 4}`, or `null`.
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

/// A model present on disk, as described by `GET /admin/models/local`.
/// Tolerant decoding: a missing or `null` key takes a default value, an extra key is ignored.
public struct LocalModel: Codable, Sendable, Equatable {
    public var id: String
    public var path: String
    public var sizeBytes: Int64?
    public var modelType: String?
    public var quantization: Quantization?
    public var customCode: Bool
    /// Missing: treated as not trusted.
    public var trusted: Bool
    /// `"embeddings"` for an embeddings model, nil for a chat model.
    public var kind: String?

    public init(id: String, path: String = "", sizeBytes: Int64? = nil, modelType: String? = nil,
                quantization: Quantization? = nil, customCode: Bool = false, trusted: Bool = false,
                kind: String? = nil) {
        self.id = id
        self.path = path
        self.sizeBytes = sizeBytes
        self.modelType = modelType
        self.quantization = quantization
        self.customCode = customCode
        self.trusted = trusted
        self.kind = kind
    }

    private enum CodingKeys: String, CodingKey {
        case id, path, quantization, trusted, kind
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
        kind = try container.decodeIfPresent(String.self, forKey: .kind)
    }
}

/// A sync or transfer in progress (`GET /admin/downloads`), read by `ReplicaStore`.
/// `state`: `verifying`, `running`, `done`, `error` or `cancelled`.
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

    /// The download is not finished: it must keep being tracked.
    public var isActive: Bool {
        state == "verifying" || state == "running"
    }
}

/// Wrapped lists, as returned by the server.
struct LocalModelsPage: Decodable {
    let models: [LocalModel]
}

struct DownloadsPage: Decodable {
    let downloads: [DownloadStatus]
}

/// Server error body: `{"error": {"type": …, "message": …}}`, with fields specific to each `type`.
struct ServerErrorBody: Decodable {
    struct Detail: Decodable {
        let type: String?
        let message: String?
        let files: [String]?
        let sizeBytes: Int64?
        let ramBytes: Int64?

        private enum CodingKeys: String, CodingKey {
            case type, message, files
            case sizeBytes = "size_bytes"
            case ramBytes = "ram_bytes"
        }
    }

    let error: Detail?

    /// Detail of an error body; `nil` if the body does not have the expected shape.
    static func detail(in body: Data) -> Detail? {
        (try? JSONDecoder().decode(ServerErrorBody.self, from: body))?.error
    }
}
