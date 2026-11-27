import Foundation

/// Faux serveur de grappe : un python3 lancé par le test. Il sert les routes de `script.json` (relu à chaque
/// requête, donc modifiable pendant un test) et journalise chaque requête dans `requests.jsonl`.
/// `GET /health` répond 200 par défaut. Le répertoire est sur la ligne de commande : un oubli se voit avec `pgrep -f`.
final class ReplicaTestServer {
    /// Une requête reçue : méthode, chemin, corps brut (vide si absent).
    struct Recorded {
        let method: String
        let path: String
        let rawBody: String

        /// Corps JSON décodé ; vide si absent ou invalide.
        var body: [String: Any] {
            guard let data = rawBody.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
                return [:]
            }
            return object
        }

        /// « MÉTHODE /chemin », pour comparer l'ordre des requêtes.
        var line: String { "\(method) \(path)" }
    }

    /// Réponse d'une route : code HTTP et corps JSON.
    struct Route {
        let status: Int
        let body: Any
    }

    private static let script = #"""
    import http.server, json, os, sys, urllib.parse

    directory = sys.argv[1]


    def read_routes():
        with open(os.path.join(directory, "script.json"), encoding="utf-8") as handle:
            return json.load(handle)


    class Handler(http.server.BaseHTTPRequestHandler):
        def handle_request(self, method):
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length).decode("utf-8") if length else ""
            path = urllib.parse.urlsplit(self.path).path
            with open(os.path.join(directory, "requests.jsonl"), "a", encoding="utf-8") as log:
                log.write(json.dumps({"method": method, "path": path, "body": raw}) + "\n")
            route = read_routes().get(method + " " + path)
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

    private let directory: URL
    private var process: Process?
    private(set) var port = 0

    var baseURL: URL { URL(string: "http://127.0.0.1:\(port)")! }

    private init(directory: URL) {
        self.directory = directory
    }

    /// Lance le serveur avec ces routes. Attend son port (au plus 5 s).
    static func start(routes: [String: Route]) async throws -> ReplicaTestServer {
        let directory = URL(fileURLWithPath: NSTemporaryDirectory(), isDirectory: true)
            .appendingPathComponent("odyssai-one-tests-replica-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        let server = ReplicaTestServer(directory: directory)
        try server.setRoutes(routes)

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
                throw ReplicaTestError.serverNotReady
            }
            try await Task.sleep(for: .milliseconds(20))
        }
        let text = try String(contentsOf: portFile, encoding: .utf8)
        guard let port = Int(text.trimmingCharacters(in: .whitespacesAndNewlines)) else {
            server.stop()
            throw ReplicaTestError.serverNotReady
        }
        server.port = port
        return server
    }

    /// Remplace les routes ; prend effet à la requête suivante. `GET /health` reste en 200 si non précisé.
    func setRoutes(_ routes: [String: Route]) throws {
        var all = routes
        if all["GET /health"] == nil {
            all["GET /health"] = Route(status: 200, body: ["status": "ok"])
        }
        var payload: [String: Any] = [:]
        for (key, route) in all {
            payload[key] = ["status": route.status, "body": route.body]
        }
        let data = try JSONSerialization.data(withJSONObject: payload)
        try data.write(to: directory.appendingPathComponent("script.json"), options: .atomic)
    }

    /// Requêtes reçues jusqu'ici, dans l'ordre.
    func requests() -> [Recorded] {
        let url = directory.appendingPathComponent("requests.jsonl")
        guard let text = try? String(contentsOf: url, encoding: .utf8) else {
            return []
        }
        return text.split(separator: "\n").compactMap { line in
            guard let data = line.data(using: .utf8),
                  let object = try? JSONSerialization.jsonObject(with: data) as? [String: String],
                  let method = object["method"], let path = object["path"] else {
                return nil
            }
            return Recorded(method: method, path: path, rawBody: object["body"] ?? "")
        }
    }

    /// Requêtes reçues hors `/health` (la sonde de redémarrage n'intéresse pas les tests de séquence).
    func requestLines() -> [String] {
        requests().filter { $0.path != "/health" }.map(\.line)
    }

    func stop() {
        guard let process, process.isRunning else {
            return
        }
        // Pas de waitUntilExit : appelé depuis un test @MainActor, il bloquerait le thread principal.
        process.terminate()
    }

    deinit {
        stop()
    }
}

enum ReplicaTestError: Error {
    case serverNotReady
}

/// Réponse JSON d'état de la grappe, avec les champs par défaut du serveur.
func replicaState(mode: String = "replica", role: String, cluster: String = "", restartRequired: Bool = false) -> ReplicaTestServer.Route {
    ReplicaTestServer.Route(status: 200, body: [
        "version": "0.1.0", "mode": mode, "server": "running", "runner": "absent", "kind": NSNull(),
        "model": NSNull(), "queue": 0, "tps": NSNull(), "error": NSNull(),
        "restart_required": restartRequired, "endpoint": NSNull(), "cluster": cluster, "role": role, "targets": [],
    ] as [String: Any])
}
