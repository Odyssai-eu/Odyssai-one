import Foundation
import Observation

/// État du serveur, affiché dans le menu.
public enum EngineState: Sendable, Equatable {
    case stopped
    case starting
    case running
    case restarting
    /// Porte les 10 dernières lignes de stderr, ou le message d'erreur de lancement.
    case failed(String)
}

/// Lance, surveille et arrête le serveur Python. Tout se passe sur le thread principal ; les
/// callbacks système (fin de processus, stderr) reviennent par une tâche `@MainActor`.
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
    /// Incrémenté à chaque lancement et à chaque arrêt : les callbacks d'un ancien processus sont ignorés.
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

    /// Sans effet si le serveur tourne déjà ou si une relance est en attente.
    public func start() {
        guard child == nil, restartTask == nil else {
            return
        }
        stderrLines = []
        stderrPartial = ""
        launch()
    }

    /// Arrête le serveur : SIGTERM, puis SIGKILL si rien ne part dans `stopGrace`. Sans effet si rien ne tourne.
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

    /// Même arrêt que `stop()`, mais bloquant et sans tâche : à utiliser quand l'app quitte. AppKit attend
    /// alors sa réponse dans une boucle imbriquée où les tâches `@MainActor` ne s'exécutent pas.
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

    /// Annule sonde et relance, invalide les callbacks du processus, et rend ce processus (nil si rien ne tourne).
    /// Sans processus ni relance en attente, ne fait rien et rend nil avec l'état intact.
    private func detachChild() -> Process? {
        guard child != nil || restartTask != nil else {
            return nil
        }
        restartTask?.cancel()
        restartTask = nil
        probeTask?.cancel()
        probeTask = nil
        // Invalide les callbacks du processus qu'on arrête : sa fin n'est pas une panne.
        generation += 1
        guard let running = child else {
            state = .stopped
            return nil
        }
        child = nil
        return running
    }

    /// Arrête puis relance, avec un historique de morts remis à zéro (bouton « Relancer »).
    public func restart() async {
        await stop()
        deaths = []
        start()
    }

    // MARK: - Processus

    private func launch() {
        generation += 1
        let gen = generation

        let process = Process()
        process.executableURL = location.python
        // Pas de `--host` : le serveur lit `host` dans sa configuration (127.0.0.1 par défaut, 0.0.0.0 en replica).
        process.arguments = ["-m", "one.server", "--port", String(port)]
        var environment = ProcessInfo.processInfo.environment
        environment["PYTHONPATH"] = location.engine.path
        // Python n'écrit jamais dans le bundle : un `.pyc` ajouté après la signature casse le sceau de l'app.
        // Le serveur transmet son environnement au runner et au serveur de décision, qui en héritent.
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        if let mlxvlmPython = location.mlxvlmPython {
            environment["ODYSSAI_ONE_PYTHON_MLXVLM"] = mlxvlmPython.path
        }
        process.environment = environment
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice

        // Le tube est lu en continu : sans lecteur il finirait plein et bloquerait le serveur.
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
            state = .failed("Impossible de lancer le serveur : \(error.localizedDescription)")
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

    // MARK: - Santé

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
        stderrLines.isEmpty ? "Le serveur s'est arrêté sans message d'erreur." : stderrLines.joined(separator: "\n")
    }
}
