import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures de la section « Réglages » : repliée au départ, dépliée dans chaque capture. La confirmation de
/// renouvellement est rendue seule, comme la confirmation de grappe.
@MainActor
enum SettingsScenarios {
    /// Clé d'exemple, longue : vérifie qu'elle ne fait pas grandir le menu.
    private static let key = "odsk_9f3b2c1e7a5d4f80b6e2c9a1d3f57b48"

    /// Dossier d'exemple, assez long pour vérifier la troncature au milieu.
    private static let folder = "/Users/exemple/Library/Application Support/Odyssai-one/models/mlx-community"

    private static let state = ServerState(
        version: "1.0.0",
        mode: "normal",
        server: "running",
        runner: "absent",
        endpoint: "http://127.0.0.1:8686/v1",
        cluster: "",
        role: "normal"
    )

    static let all: [Snapshot] = [
        menu("settings-default", SettingsPanel(launchAtLogin: .unavailable)),
        menu("settings-published", SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: true, modelsDir: folder, apiKey: key
        )),
        menu("settings-key-visible", SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: true, modelsDir: folder, apiKey: key
        ), revealed: true),
        menu("settings-needs-restart", SettingsPanel(
            launchAtLogin: .disabled, autoload: false, published: true, modelsDir: folder, apiKey: key, needsRestart: true
        )),
        menu("settings-approval", SettingsPanel(
            launchAtLogin: .requiresApproval, autoload: true, modelsDir: folder, apiKey: key
        )),
        menu("settings-error", SettingsPanel(
            launchAtLogin: .disabled, autoload: false, published: false, modelsDir: folder, apiKey: key,
            lastError: "Le moteur a refusé la publication : la clé d'API est absente de sa configuration."
        )),
        menu("settings-legal", SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: false, modelsDir: folder, apiKey: key
        ), licensesAvailable: true),
        Snapshot(name: "settings-renew-confirm", width: 360, view: AnyView(RenewKeyConfirmView(onCancel: {}, onRenew: {}))),
    ]

    /// Le menu, section Réglages dépliée, avec des valeurs d'exemple.
    private static func menu(_ name: String, _ settings: SettingsPanel, revealed: Bool = false,
                             licensesAvailable: Bool = false) -> Snapshot {
        let dashboard = Dashboard(state: state, memory: MemoryUsage(
            usedBytes: UInt64(9.6 * Scenario.gib),
            totalBytes: UInt64(32 * Scenario.gib)
        ))
        return Snapshot(name: name, width: 320, view: AnyView(MenuView(
            engine: .running,
            dashboard: dashboard,
            events: [],
            version: "0.1.0 (1)",
            commandError: nil,
            busy: false,
            onCommand: { _ in },
            onMode: { _ in },
            onModels: {},
            onRestart: {},
            onQuit: {},
            settings: settings,
            settingsExpanded: true,
            settingsRevealed: revealed,
            licensesAvailable: licensesAvailable
        )))
    }
}
