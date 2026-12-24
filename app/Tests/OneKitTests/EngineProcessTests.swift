import Foundation
import Testing
import OneKit

/// Fake engine: a temporary folder, an executable shell "python" and a small HTTP server
/// that responds 200 on /health. The scripts write their pid, their launches and their environment.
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

    /// Replaces the "python" with `script` (executable). No effect on an already launched process.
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

    /// Kills the recorded process (if it is still running), then deletes the folder. Without this, a test that exits
    /// before its `stop()` leaves a live server whose command line contains this folder.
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

    /// Launches the fake server: writes pid, launch and environment, then replaces the shell with the server.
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

    /// Writes three lines to stderr and exits with code 1, on every launch.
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

    /// Never listens. With `ignoringTerm`, ignores SIGTERM (the exec'd process keeps the ignorance).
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
@Suite("EngineProcess with fake server", .serialized)
struct EngineProcessTests {
    @Test("start up to running, stop: the child process is dead")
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

    @Test("PYTHONPATH, ODYSSAI_ONE_PYTHON_MLXVLM and PYTHONDONTWRITEBYTECODE received by the child")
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
        // Without this variable, Python writes `.pyc` files into the bundle and breaks the signature seal.
        #expect(lines.dropFirst(2).first == "1")
        await engine.stop()
    }

    @Test("the child does not receive --host: the server reads its host from its configuration")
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

    @Test("repeated crash: restarting, then failed with stderr, then no more relaunches")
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
            Issue.record("failed expected, got \(engine.state)")
            return
        }
        #expect(text.contains("boom 1"))
        #expect(text.contains("boom 3"))
        #expect(fake.launchCount() == 3)

        try await Task.sleep(for: .milliseconds(300))
        #expect(engine.state == .failed(text))
        #expect(fake.launchCount() == 3)
    }

    @Test("executable not found: failed immediately, without relaunch")
    func missingExecutable() {
        let location = EngineLocation(
            python: URL(fileURLWithPath: "/nonexistent/odyssai-python"),
            engine: URL(fileURLWithPath: "/nonexistent/engine")
        )
        let engine = EngineProcess(location: location, port: freePort(), healthInterval: 0.05)

        engine.start()
        #expect(isFailed(engine.state))
    }

    @Test("child killed externally: relaunched, then running")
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

    @Test("restart() after failed: relaunched with the fixed server, then running")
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

    @Test("stop() on a child that ignores SIGTERM: SIGKILL after the grace period")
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
