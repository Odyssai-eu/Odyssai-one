import AppKit
import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures du tableau de bord : une fenêtre de 960 x 640 par onglet. Les onglets Modèles, Grappe et Réglages
/// ont leurs fichiers ; ici, la vue d'ensemble et le fabricant commun `snapshot`.
@MainActor
enum DashboardScenarios {
    static let size = CGSize(width: 960, height: 640)

    /// Icône de l'app pour les captures : le PNG du dépôt (assets/AppIcon-1024.png), à défaut l'icône d'AppKit.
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

    /// Une capture du tableau de bord à sa taille de référence, sur l'onglet `section`, avec les valeurs passées.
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
                    version: "0.1.0 (1)",
                    appIcon: appIcon,
                    models: models,
                    replica: replica,
                    settings: settings,
                    settingsRevealed: settingsRevealed,
                    settingsPasteOpened: settingsPasteOpened,
                    licensesAvailable: licensesAvailable
                )
                .frame(width: size.width, height: size.height)
                // Une capture hors écran n'est jamais la fenêtre active : sans cela la barre laterale se dessine grisée.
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
        snapshot("dashboard-overview-error", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "error",
                model: Scenario.qwen,
                error: "Le runner s'est arrêté pendant le chargement de Qwen3-4B.\n"
                    + "Mémoire insuffisante pour les poids : 48 Go requis, 32 Go disponibles."
            ),
            memory: Scenario.memory(used: 30.1, total: 32)
        ), events: [
            Scenario.event(3, "error", ["message": .string("chargement interrompu")]),
            Scenario.event(2, "load", ["model": .string(Scenario.qwen)]),
        ]),
        snapshot("dashboard-overview-failed", section: .overview, dashboard: nil, engine: .failed(
            "OSError: [Errno 48] Address already in use: port 8686"
        )),
        // Activité en direct : une génération avec une file, sur un master qui répartit vers une replica.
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
        // Préremplissage seul : aucune génération encore, le débit reste celui de la dernière requête.
        snapshot("dashboard-overview-activity-prefill", section: .overview, dashboard: Dashboard(
            state: Scenario.state(
                runner: "busy",
                model: Scenario.qwen,
                tps: 31.5,
                activity: .init(active: 1, prefill: .init(done: 1240, total: 3000), tps: 0)
            ),
            memory: Scenario.memory(used: 18.2, total: 32)
        )),
        // Modèle d'embeddings prêt à côté du chat, avec deux requêtes en cours.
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
        // Largeur minimale de la fenêtre : les tuiles passent sur deux rangées.
        snapshot("dashboard-overview-narrow", section: .overview, dashboard: Dashboard(
            state: Scenario.state(runner: "ready", model: Scenario.qwen, tps: 31.5),
            memory: Scenario.memory(used: 18.2, total: 32)
        ), events: [
            Scenario.event(1, "done", ["tokens": .number(96), "tps": .number(30.8), "finish_reason": .string("stop")]),
        ], size: CGSize(width: 820, height: 560)),
    ]
}
