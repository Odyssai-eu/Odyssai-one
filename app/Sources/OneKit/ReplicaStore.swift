import Foundation
import Observation

/// Cluster state, held by the app: role, pairing, replicas (master), discovered masters (unpaired
/// replica), sync in progress (paired replica). Polling only runs in replica mode:
/// as soon as a read shows another mode, the loop stops by itself.
@MainActor
@Observable
public final class ReplicaStore {
    /// `master` or `replica`, as reported by the server.
    public private(set) var role = ""
    /// Cluster label; empty string if not paired.
    public private(set) var cluster = ""
    /// Replicas seen by the master.
    public private(set) var rows: [ReplicaRow] = []
    /// Masters discovered by an unpaired replica.
    public private(set) var masters: [Peer] = []
    /// Last pairing code issued by the master.
    public private(set) var pairing: PairingCode?
    /// Summary of the transfer in progress for a paired replica, otherwise nil.
    public private(set) var syncText: String?
    /// Message of the last failed action; cleared after `errorDuration`.
    public private(set) var lastError: String?
    /// The server has a configuration change pending a restart.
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

    // MARK: - Polling

    /// Starts polling. No effect if already started.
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

    /// Re-reads the cluster state right away (after an action).
    public func refresh() async {
        _ = await poll()
    }

    private func endLoop(_ id: UUID) {
        if loopID == id {
            loopID = nil
            loopTask = nil
        }
    }

    /// A full read. Returns `false` when the server is not in replica mode (the loop stops).
    /// An unreachable server just skips this round: the loop retries.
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

    /// Active transfer from `/admin/downloads`: "Syncing 42%", "Verifying…", or nil.
    private func syncSummary() async -> String? {
        guard let page = try? await get(DownloadsPage.self, "/admin/downloads"),
              let active = page.downloads.first(where: { $0.state == "running" || $0.state == "verifying" }) else {
            return nil
        }
        if active.state == "verifying" {
            return Copy.replicaVerifying
        }
        guard active.bytesTotal > 0 else {
            return Copy.replicaSyncing
        }
        let percent = Int((Double(active.bytesDone) / Double(active.bytesTotal) * 100).rounded())
        return Copy.syncPercent(percent)
    }

    // MARK: - Actions

    /// Switches to master or replica.
    public func setRole(_ role: String) async {
        do {
            let result = try await decodePost(RoleResult.self, "/admin/role", body: ["role": role])
            self.role = result.role
        } catch {
            show(error)
        }
        await refresh()
    }

    /// Requests a pairing code from the master.
    public func newPairingCode() async {
        do {
            pairing = try await decodePost(PairingCode.self, "/admin/cluster/pairing-code", body: [:])
        } catch {
            show(error)
        }
    }

    /// Joins the master's cluster with the code. A code that is not eight digits is rejected without a request.
    public func join(master: Peer, code: String) async {
        guard let normalized = PairingFormat.normalize(code) else {
            showMessage(Copy.codeDigits)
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

    /// Leaves the cluster.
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

    // MARK: - Errors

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
