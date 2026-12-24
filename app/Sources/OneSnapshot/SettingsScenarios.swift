import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures of the Settings tab (in the dashboard) and of the key renewal confirmation.
@MainActor
enum SettingsScenarios {
    /// Sample key, long: checks that it does not overflow the line.
    private static let key = "odsk_9f3b2c1e7a5d4f80b6e2c9a1d3f57b48"

    /// Sample folder, long enough to check middle truncation.
    private static let folder = "/Users/exemple/Library/Application Support/Odyssai-one/models/mlx-community"

    private static let dashboard = Dashboard(
        state: Scenario.state(),
        memory: Scenario.memory(used: 9.6, total: 32)
    )

    static let all: [Snapshot] = [
        DashboardScenarios.snapshot("dashboard-settings", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: true, modelsDir: folder, apiKey: key
        ), licensesAvailable: true),
        // Continuous batching locked: a model is loaded, the switch is disabled and the help text says so.
        DashboardScenarios.snapshot("dashboard-settings-batch-locked", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .enabled, autoload: true, batch: true, batchLocked: true, published: false, modelsDir: folder, apiKey: nil
        ), licensesAvailable: true),
        DashboardScenarios.snapshot("dashboard-settings-restart", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .requiresApproval, autoload: false, published: true, modelsDir: folder, apiKey: key,
            needsRestart: true
        )),
        DashboardScenarios.snapshot("dashboard-settings-error", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .disabled, autoload: false, published: false, modelsDir: folder, apiKey: key,
            lastError: "The engine could not save the API key."
        ), settingsRevealed: true),
        // Three key states: none and not published; none and published (warning); "Paste…" field open.
        DashboardScenarios.snapshot("dashboard-settings-no-key", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: false, modelsDir: folder, apiKey: nil
        ), licensesAvailable: true),
        DashboardScenarios.snapshot("dashboard-settings-no-key-published", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: true, modelsDir: folder, apiKey: nil, needsRestart: true
        ), licensesAvailable: true),
        DashboardScenarios.snapshot("dashboard-settings-paste", section: .settings, dashboard: dashboard, settings: SettingsPanel(
            launchAtLogin: .enabled, autoload: true, published: true, modelsDir: folder, apiKey: nil
        ), settingsPasteOpened: true),
        Snapshot(name: "settings-renew-confirm", width: 360, view: AnyView(RenewKeyConfirmView(onCancel: {}, onRenew: {}))),
    ]
}
