import Foundation
import Testing
import OneKit

/// Faux serveur : un `python3` lancé par le test. Il tient un état modifiable par les commandes, garde la
/// dernière requête POST (route et corps) et répond 409 à `unload`, lentement à `cancel`.
private final class CommandServer {
    static let script = #"""
    import http.server, json, sys, time, urllib.parse

    port = int(sys.argv[1])
    STATE = {"version": "0.1.0", "mode": "normal", "server": "running", "runner": "ready", "kind": None,
             "model": "demo", "queue": 0, "tps": None, "error": None, "restart_required": False,
             "endpoint": None, "cluster": "", "role": "", "targets": []}
    LAST = {"path": None, "body": None}


    class Handler(http.server.BaseHTTPRequestHandler):
        def reply(self, status, payload):
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            if url.path == "/admin/state":
                self.reply(200, STATE)
            elif url.path == "/admin/last":
                self.reply(200, LAST)
            else:
                self.reply(404, {"error": {"type": "not_found", "message": "not found"}})

        def do_POST(self):
            raw = self.rfile.read(int(self.headers.get("Content-Length", 0))).decode()
            LAST["path"] = self.path
            LAST["body"] = json.loads(raw) if raw else None
            if self.path == "/admin/stop":
                STATE["server"] = "stopped"
                self.reply(200, {"server": "stopped"})
            elif self.path == "/admin/start":
                STATE["server"] = "running"
                self.reply(200, {"server": "running"})
            elif self.path == "/admin/cancel":
                time.sleep(0.5)
                self.reply(200, {"status": "ok"})
            elif self.path == "/admin/unload":
                self.reply(409, {"error": {"type": "busy", "message": "Un chargement est en cours."}})
            elif self.path == "/admin/mode":
                STATE["mode"] = LAST["body"]["mode"]
                self.reply(200, {"mode": STATE["mode"]})
            else:
                self.reply(404, {"error": {"type": "not_found", "message": "not found"}})

        def log_message(self, *args):
            pass


    http.server.ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
    """#

    let port: Int
    private let process: Process

    var baseURL: URL { URL(string: "http://127.0.0.1:\(port)")! }

    private init(port: Int) throws {
        self.port = port
        process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-c", Self.script, String(port)]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
    }

    static func started(port: Int) async throws -> CommandServer {
        let server = try CommandServer(port: port)
        let probe = EngineClient(baseURL: server.baseURL, timeout: 1)
        let deadline = ContinuousClock.now + .seconds(5)
        while (try? await probe.state()) == nil {
            if ContinuousClock.now >= deadline {
                throw CommandTestError.serverNotReady
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        return server
    }

    /// Dernière requête POST reçue : route et corps JSON.
    func last() async throws -> (path: String, body: [String: String]) {
        let data = try await EngineClient(baseURL: baseURL).get("/admin/last")
        let object = try JSONSerialization.jsonObject(with: data) as? [String: Any] ?? [:]
        return (object["path"] as? String ?? "", object["body"] as? [String: String] ?? [:])
    }

    /// Envoie SIGTERM sans attendre : `waitUntilExit` bloquerait le thread principal (acteur MainActor des tests).
    func stop() {
        guard process.isRunning else {
            return
        }
        process.terminate()
    }

    deinit {
        stop()
    }
}

private enum CommandTestError: Error {
    case noPort
    case serverNotReady
}

/// Port libre, demandé à Python (bind sur le port 0), puis rendu.
private func freePort() throws -> Int {
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
    process.arguments = [
        "-c",
        "import socket; s = socket.socket(); s.bind(('127.0.0.1', 0)); print(s.getsockname()[1])",
    ]
    let output = Pipe()
    process.standardOutput = output
    try process.run()
    // Pas de waitUntilExit : appelé depuis un test @MainActor, il bloquerait le thread principal.
    let data = output.fileHandleForReading.readDataToEndOfFile()
    guard let port = Int(String(decoding: data, as: UTF8.self).trimmingCharacters(in: .whitespacesAndNewlines)) else {
        throw CommandTestError.noPort
    }
    return port
}

@MainActor
@Suite("CommandCenter contre un serveur local", .serialized)
struct CommandCenterTests {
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

    /// Tableau de bord non démarré : il ne se rafraîchit que par `refreshNow()`.
    private func makeCenter(port: Int, errorDuration: TimeInterval = 5) -> (CommandCenter, DashboardModel) {
        let client = EngineClient(baseURL: URL(string: "http://127.0.0.1:\(port)")!, timeout: 2)
        let dashboard = DashboardModel(client: client, memory: { nil })
        let center = CommandCenter(client: client, dashboard: dashboard, errorDuration: errorDuration)
        return (center, dashboard)
    }

    @Test("commande réussie : route POST, pas d'erreur, rafraîchissement immédiat")
    func successSendsRouteAndRefreshes() async throws {
        let server = try await CommandServer.started(port: try freePort())
        defer { server.stop() }
        let (center, dashboard) = makeCenter(port: server.port)
        #expect(dashboard.dashboard.health == .unreachable)

        await center.perform(.stop)

        let last = try await server.last()
        #expect(last.path == "/admin/stop")
        #expect(center.lastError == nil)
        #expect(center.inFlight == nil)
        #expect(dashboard.dashboard.health == .suspended)
    }

    @Test("409 avec corps d'erreur : lastError = message du serveur")
    func httpErrorShowsServerMessage() async throws {
        let server = try await CommandServer.started(port: try freePort())
        defer { server.stop() }
        let (center, _) = makeCenter(port: server.port)

        await center.perform(.unload)

        #expect(center.lastError == "Un chargement est en cours.")
    }

    @Test("serveur absent : « Moteur injoignable »")
    func unreachableServer() async throws {
        let (center, _) = makeCenter(port: try freePort())

        await center.perform(.start)

        #expect(center.lastError == "Moteur injoignable")
    }

    @Test("l'erreur s'efface après errorDuration")
    func errorClearsAfterDuration() async throws {
        let server = try await CommandServer.started(port: try freePort())
        defer { server.stop() }
        let (center, _) = makeCenter(port: server.port, errorDuration: 0.1)

        await center.perform(.unload)
        #expect(center.lastError != nil)

        #expect(await waitUntil { center.lastError == nil })
    }

    @Test("setMode envoie {\"mode\":\"decision\"} sur /admin/mode")
    func setModeSendsBody() async throws {
        let server = try await CommandServer.started(port: try freePort())
        defer { server.stop() }
        let (center, _) = makeCenter(port: server.port)

        await center.setMode("decision")

        let last = try await server.last()
        #expect(last.path == "/admin/mode")
        #expect(last.body == ["mode": "decision"])
        #expect(center.lastError == nil)
        #expect(center.modeInFlight == false)
    }

    @Test("déchargement des embeddings : POST /admin/unload avec le genre, indicateur retombé")
    func unloadEmbeddingsSendsKind() async throws {
        let server = try await CommandServer.started(port: try freePort())
        defer { server.stop() }
        let (center, _) = makeCenter(port: server.port)

        await center.unloadEmbeddings()

        let last = try await server.last()
        #expect(last.path == "/admin/unload")
        #expect(last.body == ["kind": "embeddings"])
        #expect(center.embeddingsInFlight == false)
        #expect(center.isBusy == false)
    }

    @Test("inFlight vaut la commande pendant l'appel lent")
    func inFlightDuringSlowCall() async throws {
        let server = try await CommandServer.started(port: try freePort())
        defer { server.stop() }
        let (center, _) = makeCenter(port: server.port)

        let task = Task { await center.perform(.cancel) }
        #expect(await waitUntil { center.inFlight == .cancel })
        #expect(center.isBusy)

        await task.value
        #expect(center.inFlight == nil)
        #expect(center.isBusy == false)
    }
}
