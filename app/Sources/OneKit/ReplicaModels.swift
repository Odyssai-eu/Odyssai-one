import Foundation

/// A peer discovered on the local network (`GET /admin/peers`). `txt` carries `role`, `version`, `model`, `cluster`.
public struct Peer: Codable, Sendable, Equatable, Identifiable {
    public var name: String
    public var host: String
    public var port: Int
    public var txt: [String: String]

    public var id: String { name }

    /// Role announced by the peer (`master` or `replica`), empty string if absent.
    public var role: String { txt["role"] ?? "" }

    public init(name: String, host: String, port: Int, txt: [String: String] = [:]) {
        self.name = name
        self.host = host
        self.port = port
        self.txt = txt
    }

    private enum CodingKeys: String, CodingKey {
        case name, host, port, txt
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decodeIfPresent(String.self, forKey: .name) ?? ""
        host = try container.decodeIfPresent(String.self, forKey: .host) ?? ""
        port = try container.decodeIfPresent(Int.self, forKey: .port) ?? 0
        // Only textual values are kept: a value of another type only loses its key.
        let raw = (try? container.decode([String: DetailValue].self, forKey: .txt)) ?? [:]
        txt = raw.compactMapValues { value in
            if case .string(let text) = value {
                return text
            }
            return nil
        }
    }
}

/// A replica as the master sees it (`GET /admin/replicas`). Tolerant decoding: `null` and unknown keys
/// never make reading fail.
public struct ReplicaStatus: Codable, Sendable, Equatable, Identifiable {
    public var name: String
    public var host: String
    public var port: Int
    /// `ok` or `unreachable`.
    public var status: String
    public var runner: String?
    public var model: String?
    public var queue: Int?
    public var tps: Double?
    public var freeDiskBytes: Int64?
    public var ramBytes: Int64?
    /// `idle`, `syncing`, `loading`, `ready` or `error`.
    public var phase: String
    public var bytesDone: Int64?
    public var bytesTotal: Int64?
    /// Server error code (`model_too_large`, `load_timeout`…) or free text.
    public var error: String?

    public var id: String { name }

    public init(
        name: String,
        host: String = "",
        port: Int = 0,
        status: String = "ok",
        runner: String? = nil,
        model: String? = nil,
        queue: Int? = nil,
        tps: Double? = nil,
        freeDiskBytes: Int64? = nil,
        ramBytes: Int64? = nil,
        phase: String = "idle",
        bytesDone: Int64? = nil,
        bytesTotal: Int64? = nil,
        error: String? = nil
    ) {
        self.name = name
        self.host = host
        self.port = port
        self.status = status
        self.runner = runner
        self.model = model
        self.queue = queue
        self.tps = tps
        self.freeDiskBytes = freeDiskBytes
        self.ramBytes = ramBytes
        self.phase = phase
        self.bytesDone = bytesDone
        self.bytesTotal = bytesTotal
        self.error = error
    }

    private enum CodingKeys: String, CodingKey {
        case name, host, port, status, runner, model, queue, tps, phase, error
        case freeDiskBytes = "free_disk_bytes"
        case ramBytes = "ram_bytes"
        case bytesDone = "bytes_done"
        case bytesTotal = "bytes_total"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        name = try container.decodeIfPresent(String.self, forKey: .name) ?? ""
        host = try container.decodeIfPresent(String.self, forKey: .host) ?? ""
        port = try container.decodeIfPresent(Int.self, forKey: .port) ?? 0
        status = try container.decodeIfPresent(String.self, forKey: .status) ?? "ok"
        runner = try? container.decodeIfPresent(String.self, forKey: .runner)
        model = try? container.decodeIfPresent(String.self, forKey: .model)
        queue = try? container.decodeIfPresent(Int.self, forKey: .queue)
        tps = try? container.decodeIfPresent(Double.self, forKey: .tps)
        freeDiskBytes = try? container.decodeIfPresent(Int64.self, forKey: .freeDiskBytes)
        ramBytes = try? container.decodeIfPresent(Int64.self, forKey: .ramBytes)
        phase = try container.decodeIfPresent(String.self, forKey: .phase) ?? "idle"
        bytesDone = try? container.decodeIfPresent(Int64.self, forKey: .bytesDone)
        bytesTotal = try? container.decodeIfPresent(Int64.self, forKey: .bytesTotal)
        error = try? container.decodeIfPresent(String.self, forKey: .error)
    }
}

/// Pairing code issued by the master (`POST /admin/cluster/pairing-code`): valid for 10 minutes, single use.
public struct PairingCode: Codable, Sendable, Equatable {
    public var code: String
    /// Unix seconds.
    public var expiresAt: Double

    public init(code: String, expiresAt: Double) {
        self.code = code
        self.expiresAt = expiresAt
    }

    private enum CodingKeys: String, CodingKey {
        case code
        case expiresAt = "expires_at"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        code = try container.decodeIfPresent(String.self, forKey: .code) ?? ""
        expiresAt = try container.decodeIfPresent(Double.self, forKey: .expiresAt) ?? 0
    }
}

/// Subset of `GET /admin/config` useful to the app. Other keys are ignored.
public struct EngineConfig: Codable, Sendable, Equatable {
    public var mode: String
    public var host: String
    public var port: Int
    public var autoload: Bool
    /// True when an API key is stored.
    public var apiKeySet: Bool
    /// True when the server is configured to listen on the local network (`host` = `0.0.0.0`).
    public var published: Bool
    /// Models folder (`models_dir`), absolute path; nil if the server did not return it.
    public var modelsDir: String?
    /// Continuous batching (`batch`): the chat runner serves several requests at once. False if absent.
    public var batch: Bool

    public init(mode: String = "normal", host: String = "127.0.0.1", port: Int = 8686, autoload: Bool = false,
                apiKeySet: Bool = false, published: Bool = false, modelsDir: String? = nil, batch: Bool = false) {
        self.mode = mode
        self.host = host
        self.port = port
        self.autoload = autoload
        self.apiKeySet = apiKeySet
        self.published = published
        self.modelsDir = modelsDir
        self.batch = batch
    }

    private enum CodingKeys: String, CodingKey {
        case mode, host, port, autoload, published, batch
        case apiKeySet = "api_key_set"
        case modelsDir = "models_dir"
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        mode = try container.decodeIfPresent(String.self, forKey: .mode) ?? "normal"
        host = try container.decodeIfPresent(String.self, forKey: .host) ?? "127.0.0.1"
        port = try container.decodeIfPresent(Int.self, forKey: .port) ?? 8686
        autoload = try container.decodeIfPresent(Bool.self, forKey: .autoload) ?? false
        apiKeySet = try container.decodeIfPresent(Bool.self, forKey: .apiKeySet) ?? false
        published = try container.decodeIfPresent(Bool.self, forKey: .published) ?? false
        modelsDir = try container.decodeIfPresent(String.self, forKey: .modelsDir)
        batch = try container.decodeIfPresent(Bool.self, forKey: .batch) ?? false
    }
}

/// Response pages of the cluster routes. A malformed item is dropped, the others are kept.
struct ReplicasPage: Decodable {
    let replicas: [ReplicaStatus]

    private enum CodingKeys: String, CodingKey {
        case replicas
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        replicas = try Lenient.list(ReplicaStatus.self, in: container, forKey: .replicas)
    }
}

struct PeersPage: Decodable {
    let peers: [Peer]

    private enum CodingKeys: String, CodingKey {
        case peers
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        peers = try Lenient.list(Peer.self, in: container, forKey: .peers)
    }
}

/// Response from `POST /admin/cluster/join`.
struct JoinResult: Decodable {
    let joined: Bool
    let cluster: String

    private enum CodingKeys: String, CodingKey {
        case joined, cluster
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        joined = try container.decodeIfPresent(Bool.self, forKey: .joined) ?? false
        cluster = try container.decodeIfPresent(String.self, forKey: .cluster) ?? ""
    }
}

/// Response from `POST /admin/role`.
struct RoleResult: Decodable {
    let role: String

    private enum CodingKeys: String, CodingKey {
        case role
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        role = try container.decodeIfPresent(String.self, forKey: .role) ?? ""
    }
}

enum Lenient {
    /// Decodes a list, skipping each element that fails to decode, without failing the list.
    static func list<T: Decodable, K: CodingKey>(_ type: T.Type, in container: KeyedDecodingContainer<K>,
                                                  forKey key: K) throws -> [T] {
        guard container.contains(key) else {
            return []
        }
        var items = try container.nestedUnkeyedContainer(forKey: key)
        var kept: [T] = []
        while !items.isAtEnd {
            if let item = try? items.decode(T.self) {
                kept.append(item)
            } else {
                // Advances the cursor by one element, whatever its shape.
                _ = try? items.decode(DetailValue.self)
            }
        }
        return kept
    }
}
