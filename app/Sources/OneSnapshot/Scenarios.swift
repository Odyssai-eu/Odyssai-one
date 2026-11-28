import Foundation
import OneKit
import OneUI
import SwiftUI

/// Une capture : son nom de fichier, sa largeur, et la vue rendue telle quelle.
@MainActor
struct Snapshot {
    let name: String
    let width: CGFloat
    let view: AnyView

    /// Toutes les captures : le menu, puis la fenêtre Modèles et ses feuilles.
    static let all: [Snapshot] = Scenario.all.map { $0.snapshot } + ModelsScenarios.all + ReplicaScenarios.all
        + SettingsScenarios.all
}

/// Un scénario : tout ce que le menu reçoit en paramètres, en dur, avec des valeurs d'exemple réalistes.
struct Scenario {
    let name: String
    let engine: EngineState
    let dashboard: Dashboard?
    let events: [ActivityEvent]
    let commandError: String?

    /// Le menu rendu avec ce scénario, à sa largeur (320 points).
    @MainActor
    var snapshot: Snapshot {
        Snapshot(name: name, width: 320, view: AnyView(MenuView(
            engine: engine,
            dashboard: dashboard,
            events: events,
            version: "0.1.0 (1)",
            commandError: commandError,
            busy: false,
            onCommand: { _ in },
            onMode: { _ in },
            onModels: {},
            onRestart: {},
            onQuit: {},
            settings: SettingsPanel(launchAtLogin: .unavailable)
        )))
    }

    static let gib: Double = 1_073_741_824

    private static let base: TimeInterval = 1_795_820_000

    private static func event(_ seq: Int, _ kind: String, _ detail: [String: DetailValue] = [:]) -> ActivityEvent {
        ActivityEvent(seq: seq, ts: base + Double(seq) * 37, kind: kind, detail: detail)
    }

    private static func state(
        server: String = "running",
        runner: String = "absent",
        mode: String = "normal",
        model: String? = nil,
        queue: Int = 0,
        tps: Double? = nil,
        error: String? = nil,
        endpoint: String? = "http://127.0.0.1:8686/v1"
    ) -> ServerState {
        ServerState(
            version: "1.0.0",
            mode: mode,
            server: server,
            runner: runner,
            kind: mode == "decision" ? "decision" : "chat",
            model: model,
            queue: queue,
            tps: tps,
            error: error,
            endpoint: endpoint,
            cluster: "local",
            role: mode
        )
    }

    private static func memory(used: Double, total: Double) -> MemoryUsage {
        MemoryUsage(usedBytes: UInt64(used * gib), totalBytes: UInt64(total * gib))
    }

    private static let qwen = "mlx-community/Qwen3-4B-4bit"

    static let all: [Scenario] = [
        Scenario(
            name: "menu-starting",
            engine: .starting,
            dashboard: nil,
            events: [],
            commandError: nil
        ),
        Scenario(
            name: "menu-no-model",
            engine: .running,
            dashboard: Dashboard(state: state(), memory: memory(used: 9.6, total: 32)),
            events: [],
            commandError: nil
        ),
        Scenario(
            name: "menu-ready",
            engine: .running,
            dashboard: Dashboard(
                state: state(runner: "ready", model: qwen, tps: 31.5),
                memory: memory(used: 18.2, total: 32)
            ),
            events: [
                event(6, "done", ["tokens": .number(412), "tps": .number(31.5), "finish_reason": .string("stop")]),
                event(5, "request", ["id": .string("req-41")]),
                event(4, "loaded", ["model": .string(qwen)]),
                event(3, "load", ["model": .string(qwen)]),
                event(2, "start"),
                event(1, "done", ["tokens": .number(96), "tps": .number(30.8), "finish_reason": .string("stop")]),
            ],
            commandError: nil
        ),
        Scenario(
            name: "menu-busy",
            engine: .running,
            dashboard: Dashboard(
                state: state(runner: "busy", model: qwen, queue: 2, tps: 29.7),
                memory: memory(used: 18.4, total: 32)
            ),
            events: [
                event(9, "request", ["id": .string("req-44")]),
                event(8, "request", ["id": .string("req-43")]),
                event(7, "done", ["tokens": .number(256), "tps": .number(29.9), "finish_reason": .string("stop")]),
                event(6, "request", ["id": .string("req-42")]),
            ],
            commandError: nil
        ),
        Scenario(
            name: "menu-error",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "error",
                    model: qwen,
                    error: "Le runner s'est arrêté pendant le chargement de Qwen3-4B.\n"
                        + "Mémoire insuffisante pour les poids : 48 Go requis, 32 Go disponibles.\n"
                        + "Déchargez les autres modèles puis relancez le chargement."
                ),
                memory: memory(used: 30.1, total: 32)
            ),
            events: [
                event(3, "error", ["message": .string("chargement interrompu")]),
                event(2, "load", ["model": .string(qwen)]),
            ],
            commandError: nil
        ),
        Scenario(
            name: "menu-unreachable",
            engine: .running,
            dashboard: Dashboard(state: nil, memory: nil),
            events: [],
            commandError: nil
        ),
        Scenario(
            name: "menu-failed",
            engine: .failed(
                "Traceback (most recent call last):\n"
                    + "  File \"/Applications/Odyssai-one.app/Contents/Resources/engine/one/server.py\", line 88, in main\n"
                    + "    serve(args.host, args.port)\n"
                    + "  File \"/Applications/Odyssai-one.app/Contents/Resources/engine/one/server.py\", line 41, in serve\n"
                    + "    httpd = ThreadingHTTPServer((host, port), Handler)\n"
                    + "  File \"/usr/local/lib/python3.12/socketserver.py\", line 456, in __init__\n"
                    + "    self.server_bind()\n"
                    + "  File \"/usr/local/lib/python3.12/http/server.py\", line 136, in server_bind\n"
                    + "    socket.socket.bind(self, address)\n"
                    + "OSError: [Errno 48] Address already in use: port 8686"
            ),
            dashboard: nil,
            events: [],
            commandError: nil
        ),
        Scenario(
            name: "menu-suspended",
            engine: .running,
            dashboard: Dashboard(
                state: state(server: "stopped", runner: "ready", model: qwen),
                memory: memory(used: 12.4, total: 32)
            ),
            events: [
                event(4, "stop"),
                event(3, "done", ["tokens": .number(128), "tps": .number(31.0), "finish_reason": .string("stop")]),
                event(2, "loaded", ["model": .string(qwen)]),
                event(1, "load", ["model": .string(qwen)]),
            ],
            commandError: nil
        ),
        Scenario(
            name: "menu-decision",
            engine: .running,
            dashboard: Dashboard(
                state: state(runner: "ready", mode: "decision", model: "d3-mini-bf16", tps: 84.2),
                memory: memory(used: 6.9, total: 32)
            ),
            events: [
                event(3, "done", ["tokens": .number(12), "tps": .number(84.2), "finish_reason": .string("stop")]),
                event(2, "request", ["id": .string("dec-7")]),
                event(1, "loaded", ["model": .string("d3-mini-bf16")]),
            ],
            commandError: nil
        ),
        Scenario(
            name: "menu-command-error",
            engine: .running,
            dashboard: Dashboard(
                state: state(runner: "ready", model: qwen, tps: 31.5),
                memory: memory(used: 18.2, total: 32)
            ),
            events: [
                event(2, "loaded", ["model": .string(qwen)]),
                event(1, "load", ["model": .string(qwen)]),
            ],
            commandError: "Changement de mode refusé : déchargez le modèle d'abord."
        ),
        Scenario(
            name: "menu-long-names",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "ready",
                    model: "mlx-community/Qwen3-30B-A3B-Instruct-2507-6bit-quantized-long-variant-name-x",
                    tps: 12.3,
                    endpoint: "http://192.168.100.200:8686/v1/openai/compatible/endpoint/with/a/very/long/path"
                ),
                memory: memory(used: 31.9, total: 32)
            ),
            events: [
                event(2, "loaded", ["model": .string("mlx-community/Qwen3-30B-A3B-Instruct-2507-6bit-quantized-long-variant-name-x")]),
                event(1, "error", ["message": .string("Le message d'erreur d'un événement peut être long et doit rester dans le menu sans le faire déborder.")]),
            ],
            commandError: nil
        ),
    ]
}
