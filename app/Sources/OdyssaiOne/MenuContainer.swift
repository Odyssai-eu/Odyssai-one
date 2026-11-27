import AppKit
import OneKit
import OneUI
import SwiftUI

/// Lien entre l'état observable (`EngineHost`, `CommandCenter`) et la vue `MenuView`, qui ne lit que des paramètres.
struct MenuContainer: View {
    let engine: EngineHost
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        let commands = engine.commands
        MenuView(
            engine: engine.state,
            dashboard: engine.dashboardModel?.dashboard,
            events: engine.dashboardModel?.events ?? [],
            version: AppVersion.display(info: Bundle.main.infoDictionary),
            commandError: commands?.lastError,
            busy: commands?.isBusy ?? false,
            onCommand: { command in
                Task { await commands?.perform(command) }
            },
            onMode: { mode in
                Task { await commands?.setMode(mode) }
            },
            onModels: {
                openWindow(id: "models")
                // L'app est en mode accessoire : sans cela la fenêtre reste derrière les autres.
                NSApplication.shared.activate(ignoringOtherApps: true)
            },
            onRestart: { engine.restart() },
            onQuit: { NSApplication.shared.terminate(nil) }
        )
    }
}

/// Icône de la barre de menus : suit le tableau de bord, et l'alerte quand le processus est en panne.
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
