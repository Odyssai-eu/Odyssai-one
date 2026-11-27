import Foundation
import Testing
import OneKit

/// Faux serveur scriptable : un python3 qui sert les routes décrites dans `script.json` (relu à chaque requête)
/// et journalise chaque requête dans `requests.jsonl`. Le port est choisi par le système et écrit dans `port`.
/// Le répertoire (`odyssai-one-tests-…`) est sur la ligne de commande : un oubli se voit avec `pgrep -f`.
private final class ModelsTestServer {
    static let script = #"""
    import http.server, json, os, sys, urllib.parse

    directory = sys.argv[1]


    def read_script():
        with open(os.path.join(directory, "script.json"), encoding="utf-8") as handle:
            return json.load(handle)


    class Handler(http.server.BaseHTTPRequestHandler):
        def handle_request(self, method):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            path = urllib.parse.urlsplit(self.path).path
            body = json.loads(raw) if raw else None
            with open(os.path.join(directory, "requests.jsonl"), "a", encoding="utf-8") as log:
                log.write(json.dumps({"method": method, "path": path, "body": body}) + "\n")
            route = read_script()["routes"].get(method + " " + path)
            if route is None:
                status, payload = 404, {"error": {"type": "not_found", "message": "not found"}}
            else:
                status, payload = route["status"], route["body"]
            data = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self.handle_request("GET")

        def do_POST(self):
            self.handle_request("POST")

        def log_message(self, *args):
            pass


    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    temporary = os.path.join(directory, "port.tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        handle.write(str(server.server_address[1]))
    os.replace(temporary, os.path.join(directory, "port"))
    server.serve_forever()
    """#

    /// Une requête reçue : méthode, chemin, corps JSON (vide si absent).
    struct Recorded {
        let method: String
        let path: String
        let body: [String: Any]
    }

    let directory: URL
    private(set) var port = 0
    private var routes: [String: [String: Any]] = [:]
    private var process: Process?

    var baseURL: URL { URL(string: "http://127.0.0.1:\(port)")! }

    private init(directory: URL) {
        self.directory = directory
    }

    static func start() async throws -> ModelsTestServer {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("odyssai-one-tests-models-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let server = ModelsTestServer(directory: directory)
        server.routes = [
            "GET /admin/state": ["status": 200, "body": [
                "version": "0.1.0", "mode": "normal", "server": "running", "runner": "absent",
                "kind": NSNull(), "model": NSNull(), "queue": 0, "tps": NSNull(), "error": NSNull(),
                "restart_required": false, "endpoint": NSNull(), "cluster": "", "role": "", "targets": [],
            ] as [String: Any]],
            "GET /admin/models/local": ["status": 200, "body": ["models": []] as [String: Any]],
            "GET /admin/catalog": ["status": 200, "body": [
                "models": [], "fetched_at": NSNull(), "stale": false, "error": NSNull(),
            ] as [String: Any]],
            "GET /admin/downloads": ["status": 200, "body": ["downloads": []] as [String: Any]],
        ]
        try server.writeScript()

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/python3")
        process.arguments = ["-c", script, directory.path]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        server.process = process

        let portFile = directory.appendingPathComponent("port")
        let deadline = ContinuousClock.now + .seconds(5)
        while !FileManager.default.fileExists(atPath: portFile.path) {
            if ContinuousClock.now >= deadline {
                server.stop()
                throw TestError.serverNotReady
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        let text = try String(contentsOf: portFile, encoding: .utf8)
        guard let port = Int(text.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            server.stop()
            throw TestError.serverNotReady
        }
        server.port = port
        return server
    }

    /// Route `"POST /admin/load"` : statut et corps de la prochaine réponse (effectifs à la requête suivante).
    func set(_ route: String, status: Int = 200, _ body: [String: Any]) throws {
        routes[route] = ["status": status, "body": body]
        try writeScript()
    }

    /// Toutes les requêtes reçues, dans l'ordre.
    func requests() -> [Recorded] {
        guard let text = try? String(contentsOf: directory.appendingPathComponent("requests.jsonl"), encoding: .utf8) else {
            return []
        }
        return text.split(separator: "\n").compactMap { line in
            guard let object = try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any] else {
                return nil
            }
            return Recorded(
                method: object["method"] as? String ?? "",
                path: object["path"] as? String ?? "",
                body: object["body"] as? [String: Any] ?? [:]
            )
        }
    }

    func posts(to path: String) -> [Recorded] {
        requests().filter { $0.method == "POST" && $0.path == path }
    }

    /// Arrêt immédiat (SIGKILL : le serveur de test n'a rien à sauver) et suppression de son répertoire.
    func stop() {
        if let process, process.isRunning {
            kill(process.processIdentifier, SIGKILL)
        }
        try? FileManager.default.removeItem(at: directory)
    }

    deinit {
        stop()
    }

    private func writeScript() throws {
        let data = try JSONSerialization.data(withJSONObject: ["routes": routes], options: [.sortedKeys])
        try data.write(to: directory.appendingPathComponent("script.json"), options: .atomic)
    }
}

private enum TestError: Error {
    case serverNotReady
}

private func localDict(_ id: String) -> [String: Any] {
    [
        "id": id, "path": "/m/\(id)", "size_bytes": 2_400_000_000, "model_type": "qwen3",
        "quantization": ["group_size": 64, "bits": 4], "custom_code": false, "trusted": true,
    ]
}

private func catalogDict(_ id: String, name: String, fits: Bool = true, minRAM: Int = 8) -> [String: Any] {
    [
        "id": id, "name": name, "family": "qwen3", "size_bytes": 2_400_000_000, "min_ram_gb": minRAM,
        "modes": ["normal"], "source": NSNull(), "notes": "", "installed": false, "fits": fits,
    ]
}

private func errorDict(_ type: String, _ message: String, _ extra: [String: Any] = [:]) -> [String: Any] {
    var error: [String: Any] = ["type": type, "message": message]
    for (key, value) in extra {
        error[key] = value
    }
    return ["error": error]
}

@MainActor
@Suite("ModelsStore contre un serveur local scriptable", .serialized)
struct ModelsStoreTests {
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

    private func makeStore(_ server: ModelsTestServer) -> ModelsStore {
        ModelsStore(client: EngineClient(baseURL: server.baseURL, timeout: 5), pollInterval: 0.05)
    }

    private let qwen = "mlx-community/Qwen3-4B-4bit"
    private let big = "mlx-community/Llama-3.3-70B-4bit"

    @Test("refresh peuple les lignes à partir du local et du catalogue")
    func refreshPopulatesRows() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("GET /admin/models/local", ["models": [localDict(qwen)]])
        try server.set("GET /admin/catalog", [
            "models": [catalogDict(qwen, name: "Qwen3 4B")], "fetched_at": 1_795_820_000.5, "stale": false, "error": NSNull(),
        ])
        let store = makeStore(server)

        await store.refresh()

        #expect(store.rows.map(\.name) == ["Qwen3 4B"])
        #expect(store.rows.first?.status == .installed)
        #expect(store.isUnreachable == false)
        #expect(store.fetchedAt == Date(timeIntervalSince1970: 1_795_820_000.5))
    }

    @Test("load : 202, pas de confirmation, corps force et allow_code à false")
    func loadAccepted() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/load", status: 202, ["status": "loading", "model": qwen])
        let store = makeStore(server)

        await store.load(id: qwen)

        #expect(store.prompt == nil)
        let posts = server.posts(to: "/admin/load")
        #expect(posts.count == 1)
        #expect(posts.last?.body["model"] as? String == qwen)
        #expect(posts.last?.body["force"] as? Bool == false)
        #expect(posts.last?.body["allow_code"] as? Bool == false)
    }

    @Test("428 : approveCode avec les fichiers ; confirmer relance avec allow_code true")
    func approveCodeThenConfirm() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/load", status: 428, errorDict(
            "untrusted_model_code", "Ce modèle contient du code.", ["files": ["tokenizer.py", "sub/mod.py", "config.py"]]
        ))
        let store = makeStore(server)

        await store.load(id: qwen)
        #expect(store.prompt == .approveCode(modelID: qwen, files: ["tokenizer.py", "sub/mod.py", "config.py"]))

        try server.set("POST /admin/load", status: 202, ["status": "loading", "model": qwen])
        await store.confirmPrompt()

        let last = server.posts(to: "/admin/load").last
        #expect(last?.body["allow_code"] as? Bool == true)
        #expect(last?.body["force"] as? Bool == false)
        #expect(store.prompt == nil)
    }

    @Test("422 model_too_large : tooLarge avec tailles ; confirmer relance avec force true")
    func tooLargeThenConfirm() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/load", status: 422, errorDict(
            "model_too_large", "Modèle trop gros.", ["size_bytes": 64_000_000_000, "ram_bytes": 34_359_738_368]
        ))
        let store = makeStore(server)

        await store.load(id: big)
        #expect(store.prompt == .tooLarge(modelID: big, sizeText: "64,0 Go", ramText: "32,0 Go"))

        try server.set("POST /admin/load", status: 202, ["status": "loading", "model": big])
        await store.confirmPrompt()

        let last = server.posts(to: "/admin/load").last
        #expect(last?.body["force"] as? Bool == true)
        #expect(last?.body["allow_code"] as? Bool == false)
    }

    @Test("428 puis 422 : la seconde relance porte allow_code true ET force true")
    func codeThenTooLarge() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/load", status: 428, errorDict("untrusted_model_code", "Code.", ["files": ["a.py"]]))
        let store = makeStore(server)

        await store.load(id: big)
        #expect(store.prompt == .approveCode(modelID: big, files: ["a.py"]))

        try server.set("POST /admin/load", status: 422, errorDict(
            "model_too_large", "Trop gros.", ["size_bytes": 64_000_000_000, "ram_bytes": 34_359_738_368]
        ))
        await store.confirmPrompt()
        #expect(store.prompt == .tooLarge(modelID: big, sizeText: "64,0 Go", ramText: "32,0 Go"))

        try server.set("POST /admin/load", status: 202, ["status": "loading", "model": big])
        await store.confirmPrompt()

        let last = server.posts(to: "/admin/load").last
        #expect(last?.body["allow_code"] as? Bool == true)
        #expect(last?.body["force"] as? Bool == true)
    }

    @Test("dismissPrompt efface la demande sans rien envoyer au serveur")
    func dismissSendsNothing() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/load", status: 428, errorDict("untrusted_model_code", "Code.", ["files": ["a.py"]]))
        let store = makeStore(server)

        await store.load(id: qwen)
        let before = server.requests().count
        store.dismissPrompt()

        #expect(store.prompt == nil)
        #expect(server.requests().count == before)
    }

    @Test("409 busy : erreur avec le message du serveur")
    func busyShowsServerMessage() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/load", status: 409, errorDict("busy", "Un chargement est déjà en cours."))
        let store = makeStore(server)

        await store.load(id: qwen)

        #expect(store.prompt == .error("Un chargement est déjà en cours."))
    }

    @Test("download : downloading, puis installed quand le serveur rend done et liste le modèle")
    func downloadThenInstalled() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("GET /admin/catalog", ["models": [catalogDict(qwen, name: "Qwen3 4B")], "fetched_at": NSNull(), "stale": false, "error": NSNull()])
        try server.set("POST /admin/download", status: 202, [
            "id": qwen, "state": "verifying", "bytes_done": 0, "bytes_total": 2_400_000_000, "error": NSNull(),
        ])
        let store = makeStore(server)
        await store.refresh()
        #expect(store.rows.first?.status == .downloadable)

        await store.download(id: qwen)
        #expect(store.rows.first?.status == .downloading(fraction: 0, stateText: "Vérification…"))

        try server.set("GET /admin/downloads", ["downloads": [
            ["id": qwen, "state": "running", "bytes_done": 1_008_000_000, "bytes_total": 2_400_000_000, "error": NSNull()],
        ]])
        let inProgress = await waitUntil {
            if case .downloading(_, "42 %") = store.rows.first?.status {
                return true
            }
            return false
        }
        #expect(inProgress)

        try server.set("GET /admin/downloads", ["downloads": [
            ["id": qwen, "state": "done", "bytes_done": 2_400_000_000, "bytes_total": 2_400_000_000, "error": NSNull()],
        ]])
        try server.set("GET /admin/models/local", ["models": [localDict(qwen)]])
        let installed = await waitUntil { store.rows.first?.status == .installed }
        #expect(installed)
        store.stop()
    }

    @Test("cancelDownload envoie la route d'annulation avec l'id")
    func cancelCallsRoute() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/download/cancel", ["cancelled": true])
        let store = makeStore(server)

        await store.cancelDownload(id: qwen)

        let last = server.posts(to: "/admin/download/cancel").last
        #expect(last?.body["id"] as? String == qwen)
        #expect(store.prompt == nil)
    }

    @Test("507 : erreur qui donne l'espace manquant en Go")
    func notEnoughDisk() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/download", status: 507, errorDict(
            "not_enough_disk", "Espace disque insuffisant.", ["needed_bytes": 2_400_000_000, "free_bytes": 1_000_000_000]
        ))
        let store = makeStore(server)

        await store.download(id: qwen)

        guard case .error(let message) = store.prompt else {
            Issue.record("erreur attendue, reçu \(String(describing: store.prompt))")
            return
        }
        #expect(message.contains("1,4 Go"))
    }

    @Test("serveur absent : isUnreachable")
    func unreachableServer() async throws {
        let server = try await ModelsTestServer.start()
        let store = makeStore(server)
        server.stop()

        await store.refresh()

        #expect(store.isUnreachable)
    }

    @Test("refreshCatalog met à jour catalogStale et catalogError")
    func refreshCatalogUpdatesStale() async throws {
        let server = try await ModelsTestServer.start()
        defer { server.stop() }
        try server.set("POST /admin/catalog/refresh", [
            "models": [], "fetched_at": 1_795_820_000.5, "stale": true, "error": "délai dépassé",
        ])
        let store = makeStore(server)

        await store.refreshCatalog()

        #expect(store.catalogStale == true)
        #expect(store.catalogError == "délai dépassé")
        #expect(store.fetchedAt != nil)
    }
}
