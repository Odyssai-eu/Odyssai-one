import Foundation
import Observation

/// Erreur HTTP du serveur. `type` et `message` viennent de `error` dans le corps JSON, s'ils sont lisibles ;
/// `body` est le corps brut, pour les champs propres à chaque erreur (`files`, `needed_bytes`…).
public enum EngineClientError: Error, Sendable, Equatable {
    case http(status: Int, type: String?, message: String?, body: Data)
}

/// Client HTTP du serveur local. `baseURL` est l'origine (`http://127.0.0.1:8686`).
public struct EngineClient: Sendable {
    public let baseURL: URL
    private let session: URLSession
    private let timeout: TimeInterval

    public init(baseURL: URL, session: URLSession = .shared, timeout: TimeInterval = 2) {
        self.baseURL = baseURL
        self.session = session
        self.timeout = timeout
    }

    public func state() async throws -> ServerState {
        let data = try await get("/admin/state")
        return try JSONDecoder().decode(ServerState.self, from: data)
    }

    /// Événements dont le `seq` est strictement supérieur à `since`.
    public func activity(since: Int) async throws -> [ActivityEvent] {
        let data = try await get("/admin/activity", query: [URLQueryItem(name: "since", value: String(since))])
        return try JSONDecoder().decode(ActivityPage.self, from: data).events
    }

    /// Envoie une commande du menu (`POST /admin/start`, `/admin/stop`, `/admin/cancel`, `/admin/unload`).
    public func run(_ command: Command) async throws {
        _ = try await post(Commands.path(for: command), body: [:])
    }

    /// `POST /admin/unload` avec un genre : `"embeddings"` décharge le modèle d'embeddings, le chat reste chargé.
    public func unload(kind: String) async throws {
        _ = try await post("/admin/unload", body: ["kind": kind])
    }

    /// `POST /admin/mode` ; le serveur refuse (409) si un modèle est chargé.
    public func setMode(_ mode: String) async throws {
        _ = try await post("/admin/mode", body: ["mode": mode])
    }

    public func get(_ path: String, query: [URLQueryItem] = []) async throws -> Data {
        var request = URLRequest(url: try url(path, query: query))
        request.timeoutInterval = timeout
        return try await perform(request)
    }

    public func post(_ path: String, body: [String: any Sendable]? = nil) async throws -> Data {
        var request = URLRequest(url: try url(path, query: []))
        request.httpMethod = "POST"
        request.timeoutInterval = timeout
        if let body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        return try await perform(request)
    }

    private func url(_ path: String, query: [URLQueryItem]) throws -> URL {
        guard var components = URLComponents(url: baseURL, resolvingAgainstBaseURL: false) else {
            throw URLError(.badURL)
        }
        components.path = path
        components.queryItems = query.isEmpty ? nil : query
        guard let url = components.url else {
            throw URLError(.badURL)
        }
        return url
    }

    /// Erreurs de transport relancées telles quelles ; statut hors 2xx -> `EngineClientError.http`.
    private func perform(_ request: URLRequest) async throws -> Data {
        let (data, response) = try await session.data(for: request)
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            let inner = (try? JSONDecoder().decode(ErrorBody.self, from: data))?.error
            throw EngineClientError.http(status: status, type: inner?.type, message: inner?.message, body: data)
        }
        return data
    }

    private struct ErrorBody: Decodable {
        struct Inner: Decodable {
            let type: String?
            let message: String?
        }
        let error: Inner?
    }

    /// Décode chaque événement séparément : un événement mal formé est écarté, les autres sont gardés.
    private struct ActivityPage: Decodable {
        let events: [ActivityEvent]

        private enum CodingKeys: String, CodingKey {
            case events
        }

        init(from decoder: Decoder) throws {
            let container = try decoder.container(keyedBy: CodingKeys.self)
            var list = try container.nestedUnkeyedContainer(forKey: .events)
            var kept: [ActivityEvent] = []
            while !list.isAtEnd {
                if let event = try? list.decode(ActivityEvent.self) {
                    kept.append(event)
                } else {
                    // Avance le curseur d'un élément : DetailValue ne lève jamais d'erreur.
                    _ = try? list.decode(DetailValue.self)
                }
            }
            events = kept
        }
    }
}

/// Alimente le tableau de bord : état toutes les `stateInterval` secondes, activité toutes les
/// `activityInterval` secondes. Une erreur ne stoppe jamais les boucles.
@MainActor
@Observable
public final class DashboardModel {
    public private(set) var dashboard = Dashboard(state: nil, memory: nil)
    public private(set) var events: [ActivityEvent] = []

    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let stateInterval: TimeInterval
    @ObservationIgnored private let activityInterval: TimeInterval
    @ObservationIgnored private let memoryProvider: @Sendable () -> MemoryUsage?
    @ObservationIgnored private var stateTask: Task<Void, Never>?
    @ObservationIgnored private var activityTask: Task<Void, Never>?
    /// Vrai après un échec de l'état : le serveur a pu redémarrer et renuméroter ses événements,
    /// donc la prochaine lecture d'activité repart de zéro au lieu de `lastSeq`.
    @ObservationIgnored private var needsActivityResync = false

    public init(
        client: EngineClient,
        stateInterval: TimeInterval = 1,
        activityInterval: TimeInterval = 2,
        memory: @escaping @Sendable () -> MemoryUsage? = { SystemMemory.current() }
    ) {
        self.client = client
        self.stateInterval = stateInterval
        self.activityInterval = activityInterval
        self.memoryProvider = memory
    }

    public func start() {
        guard stateTask == nil else {
            return
        }
        let interval = stateInterval
        stateTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let model = self else {
                    return
                }
                await model.refreshState()
                try? await Task.sleep(for: .seconds(interval))
            }
        }
        let activityInterval = activityInterval
        activityTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let model = self else {
                    return
                }
                await model.refreshActivity()
                try? await Task.sleep(for: .seconds(activityInterval))
            }
        }
    }

    public func stop() {
        stateTask?.cancel()
        stateTask = nil
        activityTask?.cancel()
        activityTask = nil
    }

    /// Relit l'état tout de suite, sans attendre la prochaine tranche (après une commande réussie).
    public func refreshNow() async {
        await refreshState()
    }

    private func refreshState() async {
        let memory = memoryProvider()
        do {
            let state = try await client.state()
            guard !Task.isCancelled else {
                return
            }
            dashboard = Dashboard(state: state, memory: memory)
        } catch {
            guard !Task.isCancelled else {
                return
            }
            dashboard = Dashboard(state: nil, memory: memory)
            needsActivityResync = true
        }
    }

    private func refreshActivity() async {
        let resync = needsActivityResync
        let since = resync ? 0 : ActivityLog.lastSeq(events)
        do {
            let fresh = try await client.activity(since: since)
            guard !Task.isCancelled else {
                return
            }
            events = ActivityLog.merged(resync ? [] : events, with: fresh)
            needsActivityResync = false
        } catch {
            // Le serveur est injoignable ou répond mal : la prochaine tranche réessaie.
        }
    }
}
