import Foundation
import Observation

/// Server state, displayed in the menu.
public enum EngineState: Sendable, Equatable {
    case stopped
    case starting
    case running
    case restarting
    /// Carries the last 10 lines of stderr, or the launch error message.
    case failed(String)
}

/// Launches, monitors and stops the Python server. Everything happens on the main thread; system
/// callbacks (process exit, stderr) come back through a `@MainActor` task.
@MainActor
@Observable
public final class EngineProcess {
    public private(set) var state: EngineState = .stopped

    public let location: EngineLocation
    public let port: Int
    public var baseURL: URL { URL(string: "http://127.0.0.1:\(port)")! }

    @ObservationIgnored private let policy: RestartPolicy
    @ObservationIgnored private let healthInterval: TimeInterval
    @ObservationIgnored private let session: URLSession
    @ObservationIgnored private let stopGrace: TimeInterval
    @ObservationIgnored private var child: Process?
    /// Incremented on every launch and every stop: callbacks from an old process are ignored.
    @ObservationIgnored private var generation = 0
    @ObservationIgnored private var deaths: [Date] = []
    @ObservationIgnored private var stderrLines: [String] = []
    @ObservationIgnored private var stderrPartial = ""
    @ObservationIgnored private var probeTask: Task<Void, Never>?
    @ObservationIgnored private var restartTask: Task<Void, Never>?

    private static let tailLimit = 10

    public init(location: EngineLocation, port: Int = 8686, policy: RestartPolicy = .init(),
                healthInterval: TimeInterval = 0.25, session: URLSession = .shared,
                stopGrace: TimeInterval = 5) {
        self.location = location
        self.port = port
        self.policy = policy
        self.healthInterval = healthInterval
        self.session = session
        self.stopGrace = stopGrace
    }

    /// No effect if the server is already running or a restart is pending.
    public func start() {
        guard child == nil, restartTask == nil else {
            return
        }
        stderrLines = []
        stderrPartial = ""
        launch()
    }

    /// Stops the server: SIGTERM, then SIGKILL if nothing exits within `stopGrace`. No effect if nothing is running.
    public func stop() async {
        guard let running = detachChild() else {
            return
        }
        if running.isRunning {
            running.terminate()
        }
        let deadline = ContinuousClock.now + .seconds(stopGrace)
        while running.isRunning, ContinuousClock.now < deadline {
            try? await Task.sleep(for: .milliseconds(20))
        }
        if running.isRunning {
            kill(running.processIdentifier, SIGKILL)
            while running.isRunning {
                try? await Task.sleep(for: .milliseconds(20))
            }
        }
        state = .stopped
    }

    /// Same stop as `stop()`, but blocking and without a task: use when the app quits. AppKit waits
    /// for its reply in a nested loop where `@MainActor` tasks do not run.
    public func stopForQuit() {
        guard let running = detachChild() else {
            return
        }
        if running.isRunning {
            running.terminate()
        }
        let deadline = Date().addingTimeInterval(stopGrace)
        while running.isRunning, Date() < deadline {
            Thread.sleep(forTimeInterval: 0.02)
        }
        if running.isRunning {
            kill(running.processIdentifier, SIGKILL)
            while running.isRunning {
                Thread.sleep(forTimeInterval: 0.02)
            }
        }
        state = .stopped
    }

    /// Cancels probe and restart, invalidates the process callbacks, and returns that process (nil if nothing is running).
    /// With no process and no pending restart, does nothing and returns nil with the state intact.
    private func detachChild() -> Process? {
        guard child != nil || restartTask != nil else {
            return nil
        }
        restartTask?.cancel()
        restartTask = nil
        probeTask?.cancel()
        probeTask = nil
        // Invalidate the callbacks of the process we are stopping: its exit is not a failure.
        generation += 1
        guard let running = child else {
            state = .stopped
            return nil
        }
        child = nil
        return running
    }

    /// Stops then restarts, with the death history reset (the "Restart" button).
    public func restart() async {
        await stop()
        deaths = []
        start()
    }

    // MARK: - Process

    private func launch() {
        generation += 1
        let gen = generation

        let process = Process()
        process.executableURL = location.python
        // No `--host`: the server reads `host` from its configuration (127.0.0.1 by default, 0.0.0.0 in replica).
        process.arguments = ["-m", "one.server", "--port", String(port)]
        var environment = ProcessInfo.processInfo.environment
        environment["PYTHONPATH"] = location.engine.path
        // Python never writes into the bundle: a `.pyc` added after signing breaks the app's seal.
        // The server passes its environment to the runner and the decision server, which inherit it.
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if let mlxvlmPython = location.mlxvlmPython {
            environment["ODYSSAI_ONE_PYTHON_MLXVLM"] = mlxvlmPython.path
        }
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice

        // The pipe is read continuously: without a reader it would fill up and block the server.
        let stderr = Pipe()
        process.standardError = stderr
        stderr.fileHandleForReading.readabilityHandler = { [weak self] handle in
            let data = handle.availableData
            guard !data.isEmpty else {
                handle.readabilityHandler = nil
                return
            }
            Task { @MainActor [weak self] in
                self?.appendStderr(data, generation: gen)
            }
        }

        process.terminationHandler = { [weak self] _ in
            Task { @MainActor [weak self] in
                self?.childEnded(generation: gen)
            }
        }

        do {
            try process.run()
        } catch {
            stderr.fileHandleForReading.readabilityHandler = nil
            state = .failed(Copy.couldNotStart(error.localizedDescription))
            return
        }
        child = process
        state = .starting
        startProbing(generation: gen)
    }

    private func childEnded(generation gen: Int) {
        guard gen == generation, child != nil else {
            return
        }
        child = nil
        probeTask?.cancel()
        probeTask = nil
        if !stderrPartial.isEmpty {
            stderrLines.append(stderrPartial)
            stderrPartial = ""
            trimStderr()
        }

        deaths.append(Date())
        switch policy.decide(deaths: deaths) {
        case .restart(let delay):
            state = .restarting
            scheduleRestart(after: delay)
        case .giveUp:
            state = .failed(stderrTail)
        }
    }

    private func scheduleRestart(after delay: TimeInterval) {
        restartTask?.cancel()
        restartTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(delay))
            guard !Task.isCancelled, let self else {
                return
            }
            self.restartTask = nil
            self.launch()
        }
    }

    // MARK: - Health

    private func startProbing(generation gen: Int) {
        probeTask?.cancel()
        let url = baseURL.appendingPathComponent("health")
        let probeSession = session
        let interval = healthInterval
        probeTask = Task { [weak self] in
            while !Task.isCancelled {
                if await Self.isHealthy(url, session: probeSession) {
                    self?.becameHealthy(generation: gen)
                    return
                }
                try? await Task.sleep(for: .seconds(interval))
            }
        }
    }

    private func becameHealthy(generation gen: Int) {
        guard gen == generation, child != nil, state == .starting else {
            return
        }
        probeTask = nil
        state = .running
    }

    private nonisolated static func isHealthy(_ url: URL, session: URLSession) async -> Bool {
        var request = URLRequest(url: url)
        request.timeoutInterval = 1
        do {
            let (_, response) = try await session.data(for: request)
            return (response as? HTTPURLResponse)?.statusCode == 200
        } catch {
            return false
        }
    }

    // MARK: - stderr

    private func appendStderr(_ data: Data, generation gen: Int) {
        guard gen == generation else {
            return
        }
        let text = stderrPartial + String(decoding: data, as: UTF8.self)
        var pieces = text.components(separatedBy: "\n")
        stderrPartial = pieces.removeLast()
        stderrLines.append(contentsOf: pieces)
        trimStderr()
    }

    private func trimStderr() {
        if stderrLines.count > Self.tailLimit {
            stderrLines.removeFirst(stderrLines.count - Self.tailLimit)
        }
    }

    private var stderrTail: String {
        stderrLines.isEmpty ? Copy.stoppedWithoutMessage : stderrLines.joined(separator: "\n")
    }
}
