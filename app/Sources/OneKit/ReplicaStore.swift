import Foundation
import Observation

/// État de la grappe, tenu par l'app : rôle, appairage, replicas (master), masters découverts (replica
/// non appairé), synchronisation en cours (replica appairé). Le sondage ne tourne qu'en mode replica :
/// dès qu'une lecture montre un autre mode, la boucle s'arrête d'elle-même.
@MainActor
@Observable
public final class ReplicaStore {
    /// `master` ou `replica`, tel que le serveur le rapporte.
    public private(set) var role = ""
    /// Étiquette de la grappe ; chaîne vide si non appairé.
    public private(set) var cluster = ""
    /// Replicas vus par le master.
    public private(set) var rows: [ReplicaRow] = []
    /// Masters découverts par un replica non appairé.
    public private(set) var masters: [Peer] = []
    /// Dernier code d'appairage émis par le master.
    public private(set) var pairing: PairingCode?
    /// Résumé du transfert en cours d'un replica appairé, sinon nil.
    public private(set) var syncText: String?
    /// Message de la dernière action échouée ; effacé après `errorDuration`.
    public private(set) var lastError: String?
    /// Le serveur a un changement de configuration en attente d'un redémarrage.
    public private(set) var needsRestart = false

    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let pollInterval: TimeInterval
    @ObservationIgnored private let errorDuration: TimeInterval
    @ObservationIgnored private var loopTask: Task<Void, Never>?
    @ObservationIgnored private var loopID: UUID?
    @ObservationIgnored private var errorTask: Task<Void, Never>?

    public init(client: EngineClient, pollInterval: TimeInterval = 2, errorDuration: TimeInterval = 5) {
        self.client = client
        self.pollInterval = pollInterval
        self.errorDuration = errorDuration
    }

    // MARK: - Sondage

    /// Lance le sondage. Sans effet si déjà lancé.
    public func start() {
        guard loopID == nil else {
            return
        }
        let id = UUID()
        loopID = id
        loopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let store = self else {
                    return
                }
                guard await store.poll() else {
                    store.endLoop(id)
                    return
                }
                let interval = store.pollInterval
                try? await Task.sleep(for: .seconds(interval))
            }
        }
    }

    public func stop() {
        loopTask?.cancel()
        loopTask = nil
        loopID = nil
    }

    /// Relit l'état de la grappe tout de suite (après une action).
    public func refresh() async {
        _ = await poll()
    }

    private func endLoop(_ id: UUID) {
        if loopID == id {
            loopID = nil
            loopTask = nil
        }
    }

    /// Une lecture complète. Rend `false` quand le serveur n'est pas en mode replica (la boucle s'arrête).
    /// Un serveur injoignable ne fait qu'ignorer ce tour : la boucle réessaie.
    private func poll() async -> Bool {
        let state: ServerState
        do {
            state = try await client.state()
        } catch {
            return true
        }
        role = state.role
        cluster = state.cluster
        needsRestart = state.restartRequired
        guard state.mode == "replica" else {
            rows = []
            masters = []
            pairing = nil
            syncText = nil
            return false
        }
        if state.role == "master" {
            masters = []
            syncText = nil
            if let page = try? await get(ReplicasPage.self, "/admin/replicas") {
                rows = page.replicas.map(ReplicaRow.init)
            }
        } else {
            rows = []
            pairing = nil
            if state.cluster.isEmpty {
                syncText = nil
                if let page = try? await get(PeersPage.self, "/admin/peers") {
                    masters = page.peers.filter { $0.role == "master" }
                }
            } else {
                masters = []
                syncText = await syncSummary()
            }
        }
        return true
    }

    /// Transfert actif d'après `/admin/downloads` : « Synchronisation 42 % », « Vérification… », ou nil.
    private func syncSummary() async -> String? {
        guard let page = try? await get(DownloadsPage.self, "/admin/downloads"),
              let active = page.downloads.first(where: { $0.state == "running" || $0.state == "verifying" }) else {
            return nil
        }
        if active.state == "verifying" {
            return "Vérification…"
        }
        guard active.bytesTotal > 0 else {
            return "Synchronisation…"
        }
        let percent = Int((Double(active.bytesDone) / Double(active.bytesTotal) * 100).rounded())
        return "Synchronisation \(percent) %"
    }

    // MARK: - Actions

    /// Passe en master ou en replica.
    public func setRole(_ role: String) async {
        do {
            let result = try await decodePost(RoleResult.self, "/admin/role", body: ["role": role])
            self.role = result.role
        } catch {
            show(error)
        }
        await refresh()
    }

    /// Demande un code d'appairage au master.
    public func newPairingCode() async {
        do {
            pairing = try await decodePost(PairingCode.self, "/admin/cluster/pairing-code", body: [:])
        } catch {
            show(error)
        }
    }

    /// Rejoint la grappe du master avec le code. Un code qui n'a pas huit chiffres est refusé sans requête.
    public func join(master: Peer, code: String) async {
        guard let normalized = PairingFormat.normalize(code) else {
            showMessage("Le code comporte 8 chiffres")
            return
        }
        do {
            _ = try await decodePost(JoinResult.self, "/admin/cluster/join", body: [
                "master": "\(master.host):\(master.port)",
                "code": normalized,
            ])
        } catch {
            show(error)
        }
        await refresh()
    }

    /// Quitte la grappe.
    public func leave() async {
        do {
            _ = try await client.post("/admin/cluster/leave", body: [:])
        } catch {
            show(error)
        }
        await refresh()
    }

    // MARK: - Transport

    private func get<T: Decodable>(_ type: T.Type, _ path: String) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.get(path))
    }

    private func decodePost<T: Decodable>(_ type: T.Type, _ path: String, body: [String: any Sendable]) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.post(path, body: body))
    }

    // MARK: - Erreurs

    private func show(_ error: Error) {
        showMessage(CommandCenter.message(for: error))
    }

    private func showMessage(_ message: String) {
        lastError = message
        errorTask?.cancel()
        let duration = errorDuration
        errorTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(duration))
            guard !Task.isCancelled else {
                return
            }
            self?.lastError = nil
            self?.errorTask = nil
        }
    }
}
