import Foundation
import Observation

/// Sends menu commands to the server and holds the displayed error. After a successful command,
/// asks the dashboard for an immediate refresh.
@MainActor
@Observable
public final class CommandCenter {
    /// Message of the last failed command; cleared after `errorDuration` or on the next successful command.
    public private(set) var lastError: String?
    /// Command currently being sent; buttons are disabled during this time.
    public private(set) var inFlight: Command?
    /// True while a mode change is in progress.
    public private(set) var modeInFlight = false
    /// True while the embeddings model is being unloaded.
    public private(set) var embeddingsInFlight = false

    /// A command, a mode change or an embeddings unload is in progress.
    public var isBusy: Bool { inFlight != nil || modeInFlight || embeddingsInFlight }

    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let dashboard: DashboardModel
    @ObservationIgnored private let errorDuration: TimeInterval
    @ObservationIgnored private var errorTask: Task<Void, Never>?

    public init(client: EngineClient, dashboard: DashboardModel, errorDuration: TimeInterval = 5) {
        self.client = client
        self.dashboard = dashboard
        self.errorDuration = errorDuration
    }

    public func perform(_ command: Command) async {
        guard !isBusy else {
            return
        }
        inFlight = command
        defer { inFlight = nil }
        do {
            try await client.run(command)
            await succeeded()
        } catch {
            failed(error)
        }
    }

    public func setMode(_ mode: String) async {
        guard !isBusy else {
            return
        }
        modeInFlight = true
        defer { modeInFlight = false }
        do {
            try await client.setMode(mode)
            await succeeded()
        } catch {
            failed(error)
        }
    }

    /// Unloads the embeddings model; the chat model is untouched.
    public func unloadEmbeddings() async {
        guard !isBusy else {
            return
        }
        embeddingsInFlight = true
        defer { embeddingsInFlight = false }
        do {
            try await client.unload(kind: "embeddings")
            await succeeded()
        } catch {
            failed(error)
        }
    }

    private func succeeded() async {
        errorTask?.cancel()
        errorTask = nil
        lastError = nil
        await dashboard.refreshNow()
    }

    private func failed(_ error: Error) {
        lastError = Self.message(for: error)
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

    /// Server message for an HTTP error; "Engine unreachable" for a transport error.
    public static func message(for error: Error) -> String {
        if let error = error as? EngineClientError, case .http(let status, _, let message, _) = error {
            return message ?? Copy.httpError(status)
        }
        if let error = error as? ReplicaSetupError {
            return error.message
        }
        if error is URLError {
            return Copy.engineUnreachable
        }
        return error.localizedDescription
    }
}
