import Foundation
import OneKit
import OneUI
import SwiftUI

/// A snapshot: its file name, its width, and the view rendered as is. `height` sets the height
/// (windows); without it, the height comes from the layout (menus).
@MainActor
struct Snapshot {
    let name: String
    let width: CGFloat
    let view: AnyView
    var height: CGFloat? = nil

    /// All snapshots: the menu, the dashboard (one file per tab), then the sheets.
    static let all: [Snapshot] = Scenario.all.map { $0.snapshot } + DashboardScenarios.all + ModelsScenarios.all
        + ReplicaScenarios.all + SettingsScenarios.all
}

/// A menu scenario: everything the menu receives as parameters, hard-coded, with realistic sample values.
struct Scenario {
    let name: String
    let engine: EngineState
    let dashboard: Dashboard?

    /// The menu rendered with this scenario, at its width (320 points).
    @MainActor
    var snapshot: Snapshot {
        Snapshot(name: name, width: 320, view: AnyView(MenuView(
            engine: engine,
            dashboard: dashboard,
            version: "0.1.3 (72)",
            onOpenDashboard: {},
            onRestart: {},
            onQuit: {}
        )))
    }

    static let gib: Double = 1_073_741_824

    private static let base: TimeInterval = 1_795_820_000

    /// Sample activity event, numbered `seq`; shared with the dashboard snapshots.
    static func event(_ seq: Int, _ kind: String, _ detail: [String: DetailValue] = [:]) -> ActivityEvent {
        ActivityEvent(seq: seq, ts: base + Double(seq) * 37, kind: kind, detail: detail)
    }

    static func state(
        server: String = "running",
        runner: String = "absent",
        mode: String = "normal",
        model: String? = nil,
        queue: Int = 0,
        tps: Double? = nil,
        error: String? = nil,
        endpoint: String? = "http://127.0.0.1:8686/v1",
        targets: [ServerState.Target] = [],
        activity: ServerState.Activity = .rest,
        embeddings: ServerState.Embeddings? = nil,
        drafterKind: String? = nil,
        attribution: String? = nil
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
            role: mode,
            targets: targets,
            activity: activity,
            embeddings: embeddings,
            drafterKind: drafterKind,
            attribution: attribution
        )
    }

    static func memory(used: Double, total: Double) -> MemoryUsage {
        MemoryUsage(usedBytes: UInt64(used * gib), totalBytes: UInt64(total * gib))
    }

    static let qwen = "mlx-community/Qwen3-4B-4bit"
    static let neutrino = "FermionResearch/Neutrino-2"
    static let neutrinoCredit = "Powered by Neutrino, Fermion Research"
    static let embedder = "anfedoro/bge-m3-mlx-fp16"

    static let all: [Scenario] = [
        Scenario(
            name: "menu-starting",
            engine: .starting,
            dashboard: nil
        ),
        Scenario(
            name: "menu-no-model",
            engine: .running,
            dashboard: Dashboard(state: state(), memory: memory(used: 9.6, total: 32))
        ),
        // A model whose license requires a credit: it is shown under the drafter line.
        Scenario(
            name: "menu-neutrino",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "ready", model: neutrino, tps: 70.3, drafterKind: "eagle3", attribution: neutrinoCredit
                ),
                memory: memory(used: 9.8, total: 16)
            )
        ),
        Scenario(
            name: "menu-ready",
            engine: .running,
            dashboard: Dashboard(
                state: state(runner: "ready", model: qwen, tps: 31.5),
                memory: memory(used: 18.2, total: 32)
            )
        ),
        // A chat model and an embeddings model ready, with two embeddings requests in progress.
        Scenario(
            name: "menu-embeddings",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "ready",
                    model: qwen,
                    tps: 31.5,
                    embeddings: .init(model: embedder, state: "ready", active: 2)
                ),
                memory: memory(used: 20.4, total: 32)
            )
        ),
        Scenario(
            name: "menu-error",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "error",
                    model: qwen,
                    error: "The runner stopped while loading Qwen3-4B.\n"
                        + "Insufficient memory for the weights: 48 GB required, 32 GB available.\n"
                        + "Unload the other models then restart the load."
                ),
                memory: memory(used: 30.1, total: 32)
            )
        ),
        // Live activity: a prefill alone, a generation with a queue, a batch of three requests.
        Scenario(
            name: "menu-activity-prefill",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "busy",
                    model: qwen,
                    tps: 31.5,
                    activity: .init(active: 1, prefill: .init(done: 1240, total: 3000), tps: 0)
                ),
                memory: memory(used: 18.2, total: 32)
            )
        ),
        Scenario(
            name: "menu-activity-decode",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "busy",
                    model: qwen,
                    tps: 31.5,
                    activity: .init(active: 1, waiting: 2, decodeTokens: 412, tps: 48.2)
                ),
                memory: memory(used: 18.2, total: 32)
            )
        ),
        Scenario(
            name: "menu-activity-batch",
            engine: .running,
            dashboard: Dashboard(
                state: state(
                    runner: "busy",
                    model: qwen,
                    tps: 31.5,
                    activity: .init(
                        active: 3,
                        prefill: .init(done: 1240, total: 3000),
                        decodeTokens: 412,
                        tps: 48.2
                    )
                ),
                memory: memory(used: 18.2, total: 32)
            )
        ),
        Scenario(
            name: "menu-unreachable",
            engine: .running,
            dashboard: Dashboard(state: nil, memory: nil)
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
            dashboard: nil
        ),
        Scenario(
            name: "menu-suspended",
            engine: .running,
            dashboard: Dashboard(
                state: state(server: "stopped", runner: "ready", model: qwen),
                memory: memory(used: 12.4, total: 32)
            )
        ),
        Scenario(
            name: "menu-decision",
            engine: .running,
            dashboard: Dashboard(
                state: state(runner: "ready", mode: "decision", model: "d3-mini-bf16", tps: 84.2),
                memory: memory(used: 6.9, total: 32)
            )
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
            )
        ),
    ]
}
