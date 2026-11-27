import Foundation
import Testing
import OneKit

/// Faux serveur : un `python3` lancé par le test, qui parle le protocole /admin/*.
/// `stop()` le tue ; chaque test l'arrête dans un `defer`.
private final class TestServer {
    static let script = #"""
    import http.server, json, sys, urllib.parse

    port = int(sys.argv[1])
    STATE = {"version": "0.1.0", "mode": "normal", "server": "running", "runner": "absent", "kind": None,
             "model": None, "queue": 0, "tps": None, "error": None, "restart_required": False,
             "endpoint": None, "cluster": "", "role": "replica", "targets": []}


    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            url = urllib.parse.urlsplit(self.path)
            since = int(urllib.parse.parse_qs(url.query).get("since", ["0"])[0])
            if url.path == "/admin/state":
                status, payload = 200, STATE
            elif url.path == "/admin/activity" and since == 1000:
                status, payload = 200, {"events": [
                    {"seq": 1001, "ts": 1.0, "kind": "start", "detail": {}},
                    {"seq": 1002, "kind": "incomplet"},
                    {"seq": 1003, "ts": 3.0, "kind": "stop", "detail": {"x": {"imbrique": 1}}},
                ]}
            elif url.path == "/admin/activity":
                status, payload = 200, {"events": [
                    {"seq": since + 1, "ts": 1795820020.5, "kind": "request", "detail": {"id": "since-%d" % since}},
                ]}
            elif url.path == "/admin/boom":
                status, payload = 500, {"error": {"message": "boom", "type": "internal"}}
            else:
                status, payload = 404, {"error": {"message": "not found", "type": "not_found"}}
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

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

    /// Lance le serveur sur `port` et attend qu'il réponde (au plus 5 s).
    static func started(port: Int) async throws -> TestServer {
        let server = try TestServer(port: port)
        let probe = EngineClient(baseURL: server.baseURL, timeout: 1)
        let deadline = ContinuousClock.now + .seconds(5)
        while (try? await probe.state()) == nil {
            if ContinuousClock.now >= deadline {
                throw TestError.serverNotReady
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        return server
    }

    func stop() {
        guard process.isRunning else {
            return
        }
        // Pas de waitUntilExit : appelé depuis un test @MainActor, il bloquerait le thread principal.
        process.terminate()
    }

    deinit {
        stop()
    }
}

private enum TestError: Error {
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
        throw TestError.noPort
    }
    return port
}

@Suite("EngineClient contre un serveur local", .serialized)
struct EngineClientTests {
    @Test("state() décode la réponse")
    func stateDecodes() async throws {
        let server = try await TestServer.started(port: try freePort())
        defer { server.stop() }
        let state = try await EngineClient(baseURL: server.baseURL).state()
        #expect(state.server == "running")
        #expect(state.runner == "absent")
        #expect(state.role == "replica")
    }

    @Test("activity(since:) envoie since et décode les événements")
    func activityDecodesAndSendsSince() async throws {
        let server = try await TestServer.started(port: try freePort())
        defer { server.stop() }
        let events = try await EngineClient(baseURL: server.baseURL).activity(since: 41)
        #expect(events == [
            ActivityEvent(seq: 42, ts: 1795820020.5, kind: "request", detail: ["id": .string("since-41")]),
        ])
    }

    @Test("un événement mal formé est écarté, les autres sont gardés")
    func malformedEventSkipped() async throws {
        let server = try await TestServer.started(port: try freePort())
        defer { server.stop() }
        let events = try await EngineClient(baseURL: server.baseURL).activity(since: 1000)
        #expect(events.map(\.seq) == [1001, 1003])
        #expect(events[1].detail == ["x": .null])
    }

    @Test("statut 500 avec corps d'erreur : EngineClientError.http avec le message")
    func httpErrorCarriesMessage() async throws {
        let server = try await TestServer.started(port: try freePort())
        defer { server.stop() }
        do {
            _ = try await EngineClient(baseURL: server.baseURL).get("/admin/boom")
            Issue.record("une erreur HTTP était attendue")
        } catch let error as EngineClientError {
            guard case .http(let status, let type, let message, _) = error else {
                Issue.record("EngineClientError.http attendu")
                return
            }
            #expect(status == 500)
            #expect(type == "internal")
            #expect(message == "boom")
        }
    }

    @Test("statut 404 : message d'erreur du corps conservé")
    func notFoundMessage() async throws {
        let server = try await TestServer.started(port: try freePort())
        defer { server.stop() }
        do {
            _ = try await EngineClient(baseURL: server.baseURL).get("/admin/absent")
            Issue.record("une erreur HTTP était attendue")
        } catch let error as EngineClientError {
            guard case .http(let status, let type, let message, _) = error else {
                Issue.record("EngineClientError.http attendu")
                return
            }
            #expect(status == 404)
            #expect(type == "not_found")
            #expect(message == "not found")
        }
    }

    @Test("serveur absent : erreur de transport relancée")
    func absentServerIsTransportError() async throws {
        let client = EngineClient(baseURL: URL(string: "http://127.0.0.1:\(try freePort())")!, timeout: 1)
        await #expect(throws: URLError.self) {
            try await client.state()
        }
    }
}

@MainActor
@Suite("DashboardModel", .serialized)
struct DashboardModelTests {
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

    @Test("injoignable quand le serveur s'arrête, rétabli quand il revient, activité sans doublon")
    func followsServerLifecycle() async throws {
        let port = try freePort()
        let first = try await TestServer.started(port: port)
        var second: TestServer?
        let model = DashboardModel(
            client: EngineClient(baseURL: URL(string: "http://127.0.0.1:\(port)")!, timeout: 1),
            stateInterval: 0.05,
            activityInterval: 0.05,
            memory: { nil }
        )
        defer {
            model.stop()
            first.stop()
            second?.stop()
        }

        model.start()
        #expect(await waitUntil { model.dashboard.health == .noModel })

        #expect(await waitUntil { model.events.count >= 3 })
        let seqs = model.events.map(\.seq)
        #expect(Set(seqs).count == seqs.count)
        #expect(seqs == seqs.sorted(by: >))

        first.stop()
        #expect(await waitUntil { model.dashboard.health == .unreachable })

        second = try await TestServer.started(port: port)
        #expect(await waitUntil { model.dashboard.health == .noModel })
    }
}
