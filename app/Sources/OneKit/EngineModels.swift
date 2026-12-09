import Foundation

/// Réponse de `GET /admin/state`. Décodage tolérant : un champ absent prend une valeur par défaut,
/// un champ inconnu est ignoré. Les valeurs de `mode`, `server` et `runner` restent des chaînes :
/// une valeur inconnue du serveur ne fait jamais échouer le décodage.
public struct ServerState: Codable, Sendable, Equatable {
    /// Un runner ou une cible servie, tel que le serveur le décrit dans `targets`.
    public struct Target: Codable, Sendable, Equatable {
        public var name: String
        public var queue: Int
        /// Nombre de requetes servies par cette cible depuis le demarrage du serveur.
        public var served: Int

        public init(name: String, queue: Int = 0, served: Int = 0) {
            self.name = name
            self.queue = queue
            self.served = served
        }

        private enum CodingKeys: String, CodingKey {
            case name, queue, served
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            name = try container.decodeIfPresent(String.self, forKey: .name) ?? ""
            queue = try container.decodeIfPresent(Int.self, forKey: .queue) ?? 0
            served = try container.decodeIfPresent(Int.self, forKey: .served) ?? 0
        }
    }

    /// Activité en direct du runner de conversation : requêtes en cours et en file, préremplissage, jetons générés,
    /// débit instantané. Absent des réponses sans runner : c'est alors le bloc de repos (`Activity.rest`).
    public struct Activity: Codable, Sendable, Equatable {
        /// Préremplissage agrégé des requêtes actives qui en font ; `done` et `total` sont des jetons.
        public struct Prefill: Codable, Sendable, Equatable {
            public var done: Int
            public var total: Int

            public init(done: Int, total: Int) {
                self.done = done
                self.total = total
            }

            private enum CodingKeys: String, CodingKey {
                case done, total
            }

            public init(from decoder: Decoder) throws {
                let container = try decoder.container(keyedBy: CodingKeys.self)
                done = try container.decodeIfPresent(Int.self, forKey: .done) ?? 0
                total = try container.decodeIfPresent(Int.self, forKey: .total) ?? 0
            }
        }

        /// Requêtes en cours dans le runner de ce Mac.
        public var active: Int
        /// Requêtes en file sur ce Mac.
        public var waiting: Int
        /// Nil quand aucune requête active ne préremplit, ou quand le runner ne le dit pas.
        public var prefill: Prefill?
        /// Jetons générés par les requêtes actives.
        public var decodeTokens: Int
        /// Débit instantané agrégé ; nil au repos.
        public var tps: Double?

        public static let rest = Activity(active: 0, waiting: 0, prefill: nil, decodeTokens: 0, tps: nil)

        public init(active: Int = 0, waiting: Int = 0, prefill: Prefill? = nil, decodeTokens: Int = 0, tps: Double? = nil) {
            self.active = active
            self.waiting = waiting
            self.prefill = prefill
            self.decodeTokens = decodeTokens
            self.tps = tps
        }

        private enum CodingKeys: String, CodingKey {
            case active, waiting, prefill
            case decodeTokens = "decode_tokens"
            case tps
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            active = try container.decodeIfPresent(Int.self, forKey: .active) ?? 0
            waiting = try container.decodeIfPresent(Int.self, forKey: .waiting) ?? 0
            prefill = try container.decodeIfPresent(Prefill.self, forKey: .prefill)
            decodeTokens = try container.decodeIfPresent(Int.self, forKey: .decodeTokens) ?? 0
            tps = try container.decodeIfPresent(Double.self, forKey: .tps)
        }
    }

    /// Modèle d'embeddings chargé à côté du chat (`embeddings` de `GET /admin/state`). Nil quand il n'y en a pas.
    public struct Embeddings: Codable, Sendable, Equatable {
        public var model: String?
        /// `absent`, `loading`, `ready`, `busy`, `stopping` ou `error`.
        public var state: String
        public var error: String?
        /// Requêtes en cours (actives et en file) sur l'embedder.
        public var active: Int

        public init(model: String? = nil, state: String = "absent", error: String? = nil, active: Int = 0) {
            self.model = model
            self.state = state
            self.error = error
            self.active = active
        }

        /// Id du modèle d'embeddings une fois chargé : nil pendant un chargement, en erreur, ou sans modèle.
        public var loadedModel: String? {
            state == "loading" || state == "error" ? nil : model
        }

        private enum CodingKeys: String, CodingKey {
            case model, state, error, active
        }

        public init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            model = try container.decodeIfPresent(String.self, forKey: .model)
            state = try container.decodeIfPresent(String.self, forKey: .state) ?? "absent"
            error = try container.decodeIfPresent(String.self, forKey: .error)
            active = try container.decodeIfPresent(Int.self, forKey: .active) ?? 0
        }
    }

    public var version: String
    /// `normal`, `replica` ou `decision`.
    public var mode: String
    /// `running` ou `stopped`.
    public var server: String
    /// `absent`, `loading`, `ready`, `busy`, `stopping` ou `error`.
    public var runner: String
    /// `nil`, `"chat"` ou `"decision"`.
    public var kind: String?
    public var model: String?
    public var queue: Int
    public var tps: Double?
    public var error: String?
    public var restartRequired: Bool
    public var endpoint: String?
    public var cluster: String
    public var role: String
    public var targets: [Target]
    public var activity: Activity
    /// Nil quand aucun modèle d'embeddings n'est chargé ni en erreur.
    public var embeddings: Embeddings?
    /// Genre du drafter du modèle chargé (`mtp`, `dflash`, ...) ; nil sans drafter.
    public var drafterKind: String?

    public init(
        version: String = "",
        mode: String = "normal",
        server: String = "running",
        runner: String = "absent",
        kind: String? = nil,
        model: String? = nil,
        queue: Int = 0,
        tps: Double? = nil,
        error: String? = nil,
        restartRequired: Bool = false,
        endpoint: String? = nil,
        cluster: String = "",
        role: String = "",
        targets: [Target] = [],
        activity: Activity = .rest,
        embeddings: Embeddings? = nil,
        drafterKind: String? = nil
    ) {
        self.version = version
        self.mode = mode
        self.server = server
        self.runner = runner
        self.kind = kind
        self.model = model
        self.queue = queue
        self.tps = tps
        self.error = error
        self.restartRequired = restartRequired
        self.endpoint = endpoint
        self.cluster = cluster
        self.role = role
        self.targets = targets
        self.activity = activity
        self.embeddings = embeddings
        self.drafterKind = drafterKind
    }

    private enum CodingKeys: String, CodingKey {
        case version, mode, server, runner, kind, model, queue, tps, error
        case restartRequired = "restart_required"
        case endpoint, cluster, role, targets, activity, embeddings, drafter
    }

    private struct Drafter: Codable {
        var kind: String?
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        version = try container.decodeIfPresent(String.self, forKey: .version) ?? ""
        mode = try container.decodeIfPresent(String.self, forKey: .mode) ?? "normal"
        server = try container.decodeIfPresent(String.self, forKey: .server) ?? "running"
        runner = try container.decodeIfPresent(String.self, forKey: .runner) ?? "absent"
        kind = try container.decodeIfPresent(String.self, forKey: .kind)
        model = try container.decodeIfPresent(String.self, forKey: .model)
        queue = try container.decodeIfPresent(Int.self, forKey: .queue) ?? 0
        tps = try container.decodeIfPresent(Double.self, forKey: .tps)
        error = try container.decodeIfPresent(String.self, forKey: .error)
        restartRequired = try container.decodeIfPresent(Bool.self, forKey: .restartRequired) ?? false
        endpoint = try container.decodeIfPresent(String.self, forKey: .endpoint)
        cluster = try container.decodeIfPresent(String.self, forKey: .cluster) ?? ""
        role = try container.decodeIfPresent(String.self, forKey: .role) ?? ""
        targets = try container.decodeIfPresent([Target].self, forKey: .targets) ?? []
            // Tolerant : un bloc d'une forme inconnue vaut le repos, il ne fait pas échouer tout l'état.
            activity = (try? container.decodeIfPresent(Activity.self, forKey: .activity)) ?? .rest
        // Tolerant comme `activity` : un bloc d'une forme inconnue vaut absent.
        embeddings = try? container.decodeIfPresent(Embeddings.self, forKey: .embeddings)
        // `drafter` : objet `{"kind": ...}` ou null. Un objet sans genre lisible vaut un drafter quand même.
        if let drafter = try? container.decodeIfPresent(Drafter.self, forKey: .drafter) {
            drafterKind = drafter.kind ?? ""
        } else {
            drafterKind = nil
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(version, forKey: .version)
        try container.encode(mode, forKey: .mode)
        try container.encode(server, forKey: .server)
        try container.encode(runner, forKey: .runner)
        try container.encodeIfPresent(kind, forKey: .kind)
        try container.encodeIfPresent(model, forKey: .model)
        try container.encode(queue, forKey: .queue)
        try container.encodeIfPresent(tps, forKey: .tps)
        try container.encodeIfPresent(error, forKey: .error)
        try container.encode(restartRequired, forKey: .restartRequired)
        try container.encodeIfPresent(endpoint, forKey: .endpoint)
        try container.encode(cluster, forKey: .cluster)
        try container.encode(role, forKey: .role)
        try container.encode(targets, forKey: .targets)
        try container.encode(activity, forKey: .activity)
        try container.encodeIfPresent(embeddings, forKey: .embeddings)
        try container.encodeIfPresent(drafterKind.map { Drafter(kind: $0) }, forKey: .drafter)
    }
}

/// Valeur d'un champ `detail` d'un événement. Toute forme JSON autre qu'une chaîne, un nombre
/// ou un booléen (null, objet, tableau) devient `.null`.
public enum DetailValue: Codable, Sendable, Equatable {
    case string(String)
    case number(Double)
    case bool(Bool)
    case null

    public init(from decoder: Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(String.self) {
            self = .string(value)
        } else if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Double.self) {
            self = .number(value)
        } else {
            self = .null
        }
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .number(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .null: try container.encodeNil()
        }
    }

    /// Texte d'une valeur pour un libellé ; `nil` pour `.null`.
    var text: String? {
        switch self {
        case .string(let value): value
        case .number(let value): NumberText.atMostOneDecimal(value)
        case .bool(let value): value ? Copy.boolTrue : Copy.boolFalse
        case .null: nil
        }
    }
}

/// Un événement de `GET /admin/activity`. Le serveur peut ajouter des champs : ils sont ignorés.
public struct ActivityEvent: Codable, Sendable, Equatable, Identifiable {
    public var seq: Int
    /// Secondes Unix.
    public var ts: Double
    public var kind: String
    public var detail: [String: DetailValue]

    public var id: Int { seq }

    public init(seq: Int, ts: Double, kind: String, detail: [String: DetailValue] = [:]) {
        self.seq = seq
        self.ts = ts
        self.kind = kind
        self.detail = detail
    }

    private enum CodingKeys: String, CodingKey {
        case seq, ts, kind, detail
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        seq = try container.decode(Int.self, forKey: .seq)
        ts = try container.decode(Double.self, forKey: .ts)
        kind = try container.decode(String.self, forKey: .kind)
        detail = (try? container.decode([String: DetailValue].self, forKey: .detail)) ?? [:]
    }
}

/// Libellés français des événements d'activité, et formatage de l'heure.
public enum ActivityFormat {
    public static func label(for event: ActivityEvent) -> String {
        let detail = event.detail
        let model = detail["model"]?.text
        switch event.kind {
        case "load":
            return model.map { Copy.loadingModel($0) } ?? Copy.loadingModelGeneric
        case "loaded":
            return model.map { Copy.modelReady($0) } ?? Copy.modelReadyGeneric
        case "unload":
            return model.map { Copy.unloadingModel($0) } ?? Copy.unloadingGeneric
        case "request":
            return Copy.request
        case "done":
            if detail["finish_reason"]?.text == "cancelled" {
                return Copy.requestCancelled
            }
            var parts: [String] = []
            if let tokens = detail["tokens"]?.text {
                parts.append("\(tokens) tokens")
            }
            if case .number(let tps) = detail["tps"] {
                parts.append("\(NumberText.oneDecimal(tps)) tok/s")
            }
            return parts.isEmpty ? Copy.response : Copy.responseWith(parts.joined(separator: ", "))
        case "cancel":
            return Copy.cancelling
        case "error":
            return detail["message"]?.text.map { Copy.errorDetail($0) } ?? Copy.error
        case "start":
            return Copy.serviceResumed
        case "stop":
            return Copy.suspended
        default:
            return event.kind
        }
    }

    /// Heure `HH:mm:ss` dans le fuseau donné.
    public static func time(_ ts: Double, timeZone: TimeZone) -> String {
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.timeZone = timeZone
        formatter.dateFormat = "HH:mm:ss"
        return formatter.string(from: Date(timeIntervalSince1970: ts))
    }
}

/// Nombres affichés selon la langue : virgule décimale en français, point en anglais.
enum NumberText {
    /// Entier avec séparateur de milliers : 1240 -> "1 240" (fr, espace fine insécable) ou "1,240" (en).
    static func grouped(_ value: Int) -> String {
        let digits = String(value.magnitude)
        var result = ""
        for (index, character) in digits.enumerated() {
            if index > 0 && (digits.count - index) % 3 == 0 {
                result += Copy.thousandsSeparator
            }
            result.append(character)
        }
        return value < 0 ? "-" + result : result
    }

    /// Une décimale, toujours : 31.5 -> "31,5" (fr) ou "31.5" (en), 31 -> "31,0".
    static func oneDecimal(_ value: Double) -> String {
        String(format: "%.1f", value).replacingOccurrences(of: ".", with: Copy.decimalSeparator)
    }

    /// Une décimale au plus : 18.2 -> "18,2", 32 -> "32".
    static func atMostOneDecimal(_ value: Double) -> String {
        let rounded = (value * 10).rounded() / 10
        if rounded == rounded.rounded() {
            return String(Int(rounded))
        }
        return oneDecimal(rounded)
    }
}
