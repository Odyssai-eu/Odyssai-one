import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures de l'onglet Réglages (dans le tableau de bord) et de la confirmation de renouvellement de clé.
@MainActor
enum SettingsScenarios {
    /// Clé d'exemple, longue : vérifie qu'elle ne fait pas déborder la ligne.
    private static let key = "odsk_9f3b2c1e7a5d4f80b6e2c9a1d3f57b48"

    /// Dossier d'exemple, assez long pour vérifier la troncature au milieu.
    private static let folder = "/Users/exemple/Library/Application Support/Odyssai-one/models/mlx-community"

    private static let dashboard = Dashboard(
        state: Scenario.state(),
        memory: Scenario.memory(used: 9.6, total: 32)
    )

    static let all: [Snapshot] = [
        DashboardScenarios.snapshot("dashboard-settings", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: true, modelsDir: folder, apiKey: key
        ), licensesAvailable: true),
        DashboardScenarios.snapshot("dashboard-settings-restart", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .requiresApproval, autoload: false, published: true, modelsDir: folder, apiKey: key,
            needsRestart: true
        )),
        DashboardScenarios.snapshot("dashboard-settings-error", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .disabled, autoload: false, published: false, modelsDir: folder, apiKey: key,
            lastError: "Le moteur a refusé la publication : la clé d'API est absente de sa configuration."
        ), settingsRevealed: true),
        Snapshot(name: "settings-renew-confirm", width: 360, view: AnyView(RenewKeyConfirmView(onCancel: {}, onRenew: {}))),
    ]
}
