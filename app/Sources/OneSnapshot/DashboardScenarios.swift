import AppKit
import Foundation
import OneKit
import OneUI
import SwiftUI

/// Dashboard snapshots: a 960 x 640 window per tab. The Models, Cluster and Settings tabs
/// have their own files; here, the overview and the shared `snapshot` builder.
@MainActor
enum DashboardScenarios {
    static let size = CGSize(width: 960, height: 640)

    /// App icon for snapshots: the repo PNG (assets/AppIcon-1024.png), falling back to the AppKit icon.
    static let appIcon: Image = {
        var root = URL(fileURLWithPath: #filePath)
        for _ in 0..<4 {
            root.deleteLastPathComponent()
        }
        let url = root.appendingPathComponent("assets/AppIcon-1024.png")
        if let image = NSImage(contentsOf: url) {
            return Image(nsImage: image)
        }
        return Image(nsImage: NSApplication.shared.applicationIconImage)
    }()

    /// A dashboard snapshot at its reference size, on the `section` tab, with the given values.
    static func snapshot(
        _ name: String,
        section: DashboardSection,
        dashboard: Dashboard?,
        engine: EngineState = .running,
        events: [ActivityEvent] = [],
        models: ModelsPanel = ModelsPanel(),
        replica: ReplicaPanel? = nil,
        settings: SettingsPanel? = nil,
        settingsRevealed: Bool = false,
        settingsPasteOpened: Bool = false,
        licensesAvailable: Bool = false,
        size: CGSize = size
    ) -> Snapshot {
        Snapshot(
            name: name,
            width: size.width,
            view: AnyView(
                DashboardWindowView(
                    section: section,
                    engine: engine,
                    dashboard: dashboard,
                    events: events,
                    version: "0.1.3 (72)",
                    appIcon: appIcon,
                    models: models,
                    replica: replica,
                    settings: settings,
                    settingsRevealed: settingsRevealed,
                    settingsPasteOpened: settingsPasteOpened,
                    licensesAvailable: licensesAvailable
                )
                .frame(width: size.width, height: size.height)
                // An offscreen snapshot is never the active window: without this the sidebar is drawn greyed out.
                .environment(\.controlActiveState, .active)
            ),
            height: size.height
        )
    }

    static let all: [Snapshot] = [
        snapshot("dashboard-overview", section: .overview, dashboard: Dashboard(
            state: Scenario.state(runner: "ready", model: Scenario.qwen, tps: 31.5),
            memory: Scenario.memory(used: 18.2, total: 32)
        ), events: [
            Scenario.event(6, "done", ["tokens": .number(412), "tps": .number(31.5), "finish_reason": .string("stop")]),
            Scenario.event(5, "request", ["id": .string("req-41")]),
            Scenario.event(4, "loaded", ["model": .string(Scenario.qwen)]),
            Scenario.event(3, "load", ["model": .string(Scenario.qwen)]),
            Scenario.event(2, "start"),
            Scenario.event(1, "done", ["tokens": .number(96), "tps": .number(30.8), "finish_reason": .string("stop")]),
        ]),
        // Four Macs serving Neutrino-2: the credit required by its license is next to the model.
        snapshot("dashboard-overview-neutrino", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "busy",
                mode: "replica",
                model: Scenario.neutrino,
                tps: 70.3,
                targets: [
                    ServerState.Target(name: "local", queue: 1, served: 12),
                    ServerState.Target(name: "mini-2", queue: 1, served: 11),
                    ServerState.Target(name: "mini-3", queue: 1, served: 11),
                    ServerState.Target(name: "mini-4", queue: 1, served: 10),
                ],
                activity: .init(active: 1, decodeTokens: 412, tps: 70.3),
                drafterKind: "eagle3",
                attribution: Scenario.neutrinoCredit
            ),
            memory: Scenario.memory(used: 9.8, total: 16)
        ), events: [
            Scenario.event(4, "request", ["id": .string("req-44")]),
            Scenario.event(3, "done", ["tokens": .number(900), "tps": .number(70.3), "finish_reason": .string("stop")]),
            Scenario.event(2, "request", ["id": .string("req-43")]),
            Scenario.event(1, "loaded", ["model": .string(Scenario.neutrino)]),
        ]),
        snapshot("dashboard-overview-error", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "error",
                model: Scenario.qwen,
                error: "The runner stopped while loading Qwen3-4B.\n"
                    + "Insufficient memory for the weights: 48 GB required, 32 GB available."
            ),
            memory: Scenario.memory(used: 30.1, total: 32)
        ), events: [
            Scenario.event(3, "error", ["message": .string("load interrupted")]),
            Scenario.event(2, "load", ["model": .string(Scenario.qwen)]),
        ]),
        snapshot("dashboard-overview-failed", section: .overview, dashboard: nil, engine: .failed(
            "OSError: [Errno 48] Address already in use: port 8686"
        )),
        // Live activity: a generation with a queue, on a master dispatching to a replica.
        snapshot("dashboard-overview-activity", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "busy",
                model: Scenario.qwen,
                tps: 31.5,
                targets: [
                    ServerState.Target(name: "local", queue: 2, served: 14),
                    ServerState.Target(name: "ultra-256a", queue: 1, served: 9),
                ],
                activity: .init(active: 3, waiting: 2, prefill: .init(done: 1240, total: 3000), decodeTokens: 412, tps: 48.2)
            ),
            memory: Scenario.memory(used: 18.2, total: 32)
        ), events: [
            Scenario.event(2, "request", ["id": .string("req-44")]),
            Scenario.event(1, "loaded", ["model": .string(Scenario.qwen)]),
        ]),
        // Prefill only: no generation yet, throughput stays that of the last request.
        snapshot("dashboard-overview-activity-prefill", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "busy",
                model: Scenario.qwen,
                tps: 31.5,
                activity: .init(active: 1, prefill: .init(done: 1240, total: 3000), tps: 0)
            ),
            memory: Scenario.memory(used: 18.2, total: 32)
        )),
        // Embeddings model ready alongside chat, with two requests in progress.
        snapshot("dashboard-overview-embeddings", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "ready",
                model: Scenario.qwen,
                tps: 31.5,
                embeddings: .init(model: Scenario.embedder, state: "ready", active: 2)
            ),
            memory: Scenario.memory(used: 20.4, total: 32)
        ), events: [
            Scenario.event(2, "loaded", ["model": .string(Scenario.embedder)]),
            Scenario.event(1, "load", ["model": .string(Scenario.embedder)]),
        ]),
        // Minimum window width: the tiles wrap onto two rows.
        snapshot("dashboard-overview-narrow", section: .overview, dashboard: Dashboard(
            state: Scenario.state(runner: "ready", model: Scenario.qwen, tps: 31.5),
            memory: Scenario.memory(used: 18.2, total: 32)
        ), events: [
            Scenario.event(1, "done", ["tokens": .number(96), "tps": .number(30.8), "finish_reason": .string("stop")]),
        ], size: CGSize(width: 820, height: 560)),
    ]
}
