import Foundation
import Testing
import OneKit

/// Faux moteur : un dossier temporaire, un « python » shell exécutable et un petit serveur HTTP
/// qui répond 200 sur /health. Les scripts écrivent leur pid, leurs lancements et leur environnement.
private struct FakeEngine {
    let directory: URL

    var python: URL { directory.appendingPathComponent("fake-python") }
    var pidFile: URL { directory.appendingPathComponent("pid") }
    var envFile: URL { directory.appendingPathComponent("env") }
    var argsFile: URL { directory.appendingPathComponent("args") }
    var runsFile: URL { directory.appendingPathComponent("runs") }

    static func make() throws -> FakeEngine {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("odyssai-one-tests-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let fake = FakeEngine(directory: directory)
        try fake.writeText(serverSource, to: directory.appendingPathComponent("server.py"))
        return fake
    }

    func location(mlxvlm: URL? = nil) -> EngineLocation {
        EngineLocation(python: python, engine: directory, mlxvlmPython: mlxvlm)
    }

    /// Remplace le « python » par `script` (exécutable). Sans effet sur un processus déjà lancé.
    func install(_ script: String) throws {
        try writeText(script, to: python)
    }

    func readPID() -> Int32? {
        guard let text = try? String(contentsOf: pidFile, encoding: .utf8) else {
            return nil
        }
        return Int32(text.trimmingCharacters(in: .whitespacesAndNewlines))
    }

    func launchCount() -> Int {
        guard let text = try? String(contentsOf: runsFile, encoding: .utf8) else {
            return 0
        }
        return text.split(separator: "\n").count
    }

    /// Tue le processus enregistré (s'il tourne encore), puis supprime le dossier. Sans cela, un test qui sort
    /// avant son `stop()` laisse un serveur vivant dont la ligne de commande contient ce dossier.
    func remove() {
        if let pid = readPID(), kill(pid, 0) == 0 {
            kill(pid, SIGKILL)
        }
        try? FileManager.default.removeItem(at: directory)
    }

    private func writeText(_ text: String, to url: URL) throws {
        try text.write(to: url, atomically: false, encoding: .utf8)
        try FileManager.default.setAttributes([.posixPermissions: 0o755], ofItemAtPath: url.path)
    }

    /// Lance le faux serveur : écrit pid, lancement et environnement, puis remplace le shell par le serveur.
    func healthyScript() -> String {
        let dir = directory.path
        return """
        #!/bin/sh
        echo $$ > '\(dir)/pid'
        echo started >> '\(dir)/runs'
        printf '%s\\n' "$PYTHONPATH" > '\(dir)/env'
        printf '%s\\n' "$ODYSSAI_ONE_PYTHON_MLXVLM" >> '\(dir)/env'
        printf '%s\\n' "$PYTHONDONTWRITEBYTECODE" >> '\(dir)/env'
        printf '%s\\n' "$@" > '\(dir)/args'
        exec /usr/bin/python3 '\(dir)/server.py' "$@"

        """
    }

    /// Écrit trois lignes sur stderr et sort avec le code 1, à chaque lancement.
    func crashingScript() -> String {
        let dir = directory.path
        return """
        #!/bin/sh
        echo started >> '\(dir)/runs'
        echo 'boom 1' >&2
        echo 'boom 2' >&2
        echo 'boom 3' >&2
        exit 1

        """
    }

    /// Ne écoute jamais. Avec `ignoringTerm`, ignore SIGTERM (le processus exec'd garde l'ignorance).
    func silentScript(ignoringTerm: Bool) -> String {
        let dir = directory.path
        let trap = ignoringTerm ? "trap '' TERM" : ""
        return """
        #!/bin/sh
        \(trap)
        echo $$ > '\(dir)/pid'
        exec /bin/sleep 600

        """
    }
}

private let serverSource = """
import http.server
import json
import sys

port = int(sys.argv[sys.argv.index("--port") + 1])


class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        ok = self.path == "/health"
        body = json.dumps({"status": "ok"} if ok else {"error": "not found"}).encode()
        self.send_response(200 if ok else 404)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

"""

@MainActor
private func waitUntil(timeout: Duration = .seconds(5), _ condition: () -> Bool) async -> Bool {
    let deadline = ContinuousClock.now + timeout
    while !condition() {
        if ContinuousClock.now >= deadline {
            return false
        }
        try? await Task.sleep(for: .milliseconds(5))
    }
    return true
}

private func isFailed(_ state: EngineState) -> Bool {
    if case .failed = state {
        return true
    }
    return false
}

private func freePort() -> Int {
    Int.random(in: 30_000..<60_000)
}

@MainActor
@Suite("EngineProcess avec faux serveur", .serialized)
struct EngineProcessTests {
    @Test("démarrage jusqu'à running, arrêt : le processus enfant est mort")
    func startThenStop() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.healthyScript())
        let engine = EngineProcess(location: fake.location(), port: freePort(), healthInterval: 0.05)

        engine.start()
        #expect(engine.state == .starting)
        let reached = await waitUntil { engine.state == .running }
        #expect(reached)

        let pid = try #require(fake.readPID())
        await engine.stop()
        #expect(engine.state == .stopped)
        #expect(kill(pid, 0) != 0)
    }

    @Test("PYTHONPATH, ODYSSAI_ONE_PYTHON_MLXVLM et PYTHONDONTWRITEBYTECODE reçus par l'enfant")
    func childEnvironment() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.healthyScript())
        let mlxvlm = URL(fileURLWithPath: "/opt/mlx/python")
        let engine = EngineProcess(location: fake.location(mlxvlm: mlxvlm), port: freePort(), healthInterval: 0.05)

        engine.start()
        let reached = await waitUntil { engine.state == .running }
        #expect(reached)

        let lines = try String(contentsOf: fake.envFile, encoding: .utf8)
            .split(separator: "\n", omittingEmptySubsequences: false)
            .map(String.init)
        #expect(lines.count >= 2)
        #expect(lines.first == fake.directory.path)
        #expect(lines.dropFirst().first == "/opt/mlx/python")
        // Sans cette variable, Python écrit des `.pyc` dans le bundle et casse le sceau de signature.
        #expect(lines.dropFirst(2).first == "1")
        await engine.stop()
    }

    @Test("l'enfant ne reçoit pas --host : le serveur lit son hôte dans sa configuration")
    func childGetsNoHostArgument() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.healthyScript())
        let port = freePort()
        let engine = EngineProcess(location: fake.location(), port: port, healthInterval: 0.05)

        engine.start()
        let reached = await waitUntil { engine.state == .running }
        #expect(reached)

        let arguments = try String(contentsOf: fake.argsFile, encoding: .utf8)
            .split(separator: "\n")
            .map(String.init)
        #expect(!arguments.contains("--host"))
        #expect(arguments == ["-m", "one.server", "--port", String(port)])
        await engine.stop()
    }

    @Test("crash répété : restarting, puis failed avec stderr, puis plus aucune relance")
    func crashLoopGivesUp() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.crashingScript())
        let policy = RestartPolicy(maxRestarts: 2, window: 60, delay: 0.05)
        let engine = EngineProcess(location: fake.location(), port: freePort(), policy: policy, healthInterval: 0.05)

        engine.start()
        var sawRestarting = false
        let deadline = ContinuousClock.now + .seconds(10)
        while !isFailed(engine.state), ContinuousClock.now < deadline {
            if engine.state == .restarting {
                sawRestarting = true
            }
            try? await Task.sleep(for: .milliseconds(1))
        }
        #expect(sawRestarting)

        guard case .failed(let text) = engine.state else {
            Issue.record("failed attendu, reçu \(engine.state)")
            return
        }
        #expect(text.contains("boom 1"))
        #expect(text.contains("boom 3"))
        #expect(fake.launchCount() == 3)

        try await Task.sleep(for: .milliseconds(300))
        #expect(engine.state == .failed(text))
        #expect(fake.launchCount() == 3)
    }

    @Test("exécutable introuvable : failed immédiatement, sans relance")
    func missingExecutable() {
        let location = EngineLocation(
            python: URL(fileURLWithPath: "/nonexistent/odyssai-python"),
            engine: URL(fileURLWithPath: "/nonexistent/engine")
        )
        let engine = EngineProcess(location: location, port: freePort(), healthInterval: 0.05)

        engine.start()
        #expect(isFailed(engine.state))
    }

    @Test("enfant tué de l'extérieur : relancé, puis running")
    func restartsAfterExternalKill() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.healthyScript())
        let policy = RestartPolicy(maxRestarts: 5, window: 60, delay: 0.05)
        let engine = EngineProcess(location: fake.location(), port: freePort(), policy: policy, healthInterval: 0.05)

        engine.start()
        let firstRunning = await waitUntil { engine.state == .running }
        #expect(firstRunning)
        let first = try #require(fake.readPID())

        kill(first, SIGKILL)
        let relaunched = await waitUntil {
            guard let current = fake.readPID() else {
                return false
            }
            return current != first && engine.state == .running
        }
        #expect(relaunched)
        await engine.stop()
    }

    @Test("restart() après failed : relancé avec le serveur corrigé, puis running")
    func restartAfterFailed() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.crashingScript())
        let policy = RestartPolicy(maxRestarts: 2, window: 60, delay: 0.05)
        let engine = EngineProcess(location: fake.location(), port: freePort(), policy: policy, healthInterval: 0.05)

        engine.start()
        let failed = await waitUntil { isFailed(engine.state) }
        #expect(failed)

        try fake.install(fake.healthyScript())
        await engine.restart()
        let reached = await waitUntil { engine.state == .running }
        #expect(reached)
        await engine.stop()
    }

    @Test("stop() sur un enfant qui ignore SIGTERM : SIGKILL après le délai de grâce")
    func stopEscalatesToKill() async throws {
        let fake = try FakeEngine.make()
        defer { fake.remove() }
        try fake.install(fake.silentScript(ignoringTerm: true))
        let engine = EngineProcess(location: fake.location(), port: freePort(), healthInterval: 0.05, stopGrace: 0.3)

        engine.start()
        let spawned = await waitUntil { fake.readPID() != nil }
        #expect(spawned)
        let pid = try #require(fake.readPID())

        let began = ContinuousClock.now
        await engine.stop()
        let elapsed = ContinuousClock.now - began

        #expect(engine.state == .stopped)
        #expect(elapsed < .seconds(3))
        #expect(kill(pid, 0) != 0)
    }
}
