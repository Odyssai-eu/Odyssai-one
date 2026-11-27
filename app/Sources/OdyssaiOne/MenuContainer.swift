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
        let replica = engine.replicaStore
        MenuView(
            engine: engine.state,
            dashboard: engine.dashboardModel?.dashboard,
            events: engine.dashboardModel?.events ?? [],
            version: AppVersion.display(info: Bundle.main.infoDictionary),
            commandError: commands?.lastError ?? engine.setupError,
            busy: (commands?.isBusy ?? false) || engine.isEnteringReplica,
            replica: replicaPanel(replica),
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
            onQuit: { NSApplication.shared.terminate(nil) },
            onEnterReplica: { engine.enterReplicaMode() },
            onRole: { role in
                Task { await replica?.setRole(role) }
            },
            onNewPairingCode: {
                Task { await replica?.newPairingCode() }
            },
            onJoin: { peer, code in
                Task { await replica?.join(master: peer, code: code) }
            },
            onLeave: {
                Task { await replica?.leave() }
            }
        )
    }

    /// Valeurs du bloc « Grappe », seulement quand le serveur est en mode replica.
    private func replicaPanel(_ store: ReplicaStore?) -> ReplicaPanel? {
        guard let store, engine.dashboardModel?.dashboard.state?.mode == "replica" else {
            return nil
        }
        return ReplicaPanel(
            role: store.role,
            cluster: store.cluster,
            rows: store.rows,
            masters: store.masters,
            pairing: store.pairing,
            syncText: store.syncText,
            lastError: store.lastError,
            needsRestart: store.needsRestart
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
