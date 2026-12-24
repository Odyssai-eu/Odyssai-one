import AppKit
import OneKit
import OneUI
import SwiftUI

/// Link between the observable state (`EngineHost`) and `MenuView`, which only reads parameters.
struct MenuContainer: View {
    let engine: EngineHost
    /// Observed: a language change recreates the menu, whose texts are frozen at construction.
    let language: LanguageStore
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        MenuView(
            engine: engine.state,
            dashboard: engine.dashboardModel?.dashboard,
            version: AppVersion.display(info: Bundle.main.infoDictionary),
            onOpenDashboard: {
                openWindow(id: "dashboard")
                // The app is in accessory mode: without this the window stays behind the others.
                NSApplication.shared.activate(ignoringOtherApps: true)
            },
            onRestart: { engine.restart() },
            onQuit: { NSApplication.shared.terminate(nil) }
        )
        .id(language.resolved)
    }
}

/// Menu bar icon: follows the dashboard, and shows an alert when the process has failed.
struct MenuBarLabel: View {
    let engine: EngineHost

    var body: some View {
        MenuBarIcon(symbolName: symbolName)
    }

    private var symbolName: String {
        if case .failed = engine.state {
            return "exclamationmark.triangle"
        }
        return engine.dashboardModel?.dashboard.symbolName ?? "circle.hexagongrid"
    }
}
