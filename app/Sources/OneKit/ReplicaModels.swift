import Foundation

/// Un pair découvert sur le réseau local (`GET /admin/peers`). `txt` porte `role`, `version`, `model`, `cluster`.
public struct Peer: Codable, Sendable, Equatable, Identifiable {
    public var name: String
    public var host: String
    public var port: Int
    public var txt: [String: String]

    public var id: String { name }

    /// Rôle annoncé par le pair (`master` ou `replica`), chaîne vide si absent.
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
        // Seules les valeurs textuelles sont gardées : une valeur d'un autre type ne fait perdre que sa clé.
        let raw = (try? container.decode([String: DetailValue].self, forKey: .txt)) ?? [:]
        txt = raw.compactMapValues { value in
            if case .string(let text) = value {
                return text
            }
            return nil
        }
    }
}

/// Un replica tel que le master le voit (`GET /admin/replicas`). Décodage tolérant : `null` et clés inconnues
/// ne font jamais échouer la lecture.
public struct ReplicaStatus: Codable, Sendable, Equatable, Identifiable {
    public var name: String
    public var host: String
    public var port: Int
    /// `ok` ou `unreachable`.
    public var status: String
    public var runner: String?
    public var model: String?
    public var queue: Int?
    public var tps: Double?
    public var freeDiskBytes: Int64?
    public var ramBytes: Int64?
    /// `idle`, `syncing`, `loading`, `ready` ou `error`.
    public var phase: String
    public var bytesDone: Int64?
    public var bytesTotal: Int64?
    /// Code d'erreur du serveur (`model_too_large`, `load_timeout`…) ou texte libre.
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

/// Code d'appairage émis par le master (`POST /admin/cluster/pairing-code`) : valable 10 minutes, usage unique.
public struct PairingCode: Codable, Sendable, Equatable {
    public var code: String
    /// Secondes Unix.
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

/// Sous-ensemble de `GET /admin/config` utile à l'app. Les autres clés sont ignorées.
public struct EngineConfig: Codable, Sendable, Equatable {
    public var mode: String
    public var host: String
    public var port: Int
    public var autoload: Bool
    /// Vrai quand une clé d'API est enregistrée.
    public var apiKeySet: Bool
    /// Vrai quand le serveur est configuré pour écouter sur le réseau local (`host` = `0.0.0.0`).
    public var published: Bool
    /// Dossier des modèles (`models_dir`), chemin absolu ; nil si le serveur ne l'a pas rendu.
    public var modelsDir: String?
    /// Lot continu (`batch`) : le runner de conversation sert plusieurs requêtes à la fois. Faux si absent.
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

/// Pages de réponse des routes de grappe. Un élément mal formé est écarté, les autres sont gardés.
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

/// Réponse de `POST /admin/cluster/join`.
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

/// Réponse de `POST /admin/role`.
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
    /// Décode une liste en écartant chaque élément qui ne se décode pas, sans faire échouer la liste.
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
                // Avance le curseur d'un élément, quelle que soit sa forme.
                _ = try? items.decode(DetailValue.self)
            }
        }
        return kept
    }
}
