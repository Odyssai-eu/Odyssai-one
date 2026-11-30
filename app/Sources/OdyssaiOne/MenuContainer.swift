import AppKit
import OneKit
import OneUI
import SwiftUI

/// Lien entre l'état observable (`EngineHost`) et `MenuView`, qui ne lit que des paramètres.
struct MenuContainer: View {
    let engine: EngineHost
    /// Observé : un changement de langue recrée le menu, dont les textes sont figés à la construction.
    let language: LanguageStore
    @Environment(\.openWindow) private var openWindow

    var body: some View {
        MenuView(
            engine: engine.state,
            dashboard: engine.dashboardModel?.dashboard,
            version: AppVersion.display(info: Bundle.main.infoDictionary),
            onOpenDashboard: {
                openWindow(id: "dashboard")
                // L'app est en mode accessoire : sans cela la fenêtre reste derrière les autres.
                NSApplication.shared.activate(ignoringOtherApps: true)
            },
            onRestart: { engine.restart() },
            onQuit: { NSApplication.shared.terminate(nil) }
        )
        .id(language.resolved)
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
