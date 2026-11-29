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
        let settings = engine.settings
        let licensesURL = Legal.licensesURL(resourceURL: Bundle.main.resourceURL, fileExists: {
            FileManager.default.fileExists(atPath: $0)
        })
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
            },
            settings: settingsPanel(settings),
            onLaunchAtLogin: { enabled in
                settings?.setLaunchAtLogin(enabled)
                Task { await settings?.refresh() }
            },
            onAutoload: { enabled in
                Task {
                    await settings?.setAutoload(enabled)
                    await settings?.refresh()
                }
            },
            onChooseModelsDir: {
                guard let path = Self.pickModelsDirectory(current: settings?.modelsDir) else {
                    return
                }
                Task { await settings?.setModelsDir(path) }
            },
            onPublish: { enabled in
                Task {
                    await settings?.setPublished(enabled)
                    await settings?.refresh()
                }
            },
            onRenewKey: {
                Task {
                    await settings?.renewApiKey()
                    await settings?.refresh()
                }
            },
            onCreateKey: {
                Task {
                    await settings?.renewApiKey()
                    await settings?.refresh()
                }
            },
            onSettingsRestart: {
                Task { await settings?.restartEngine() }
            },
            licensesAvailable: licensesURL != nil,
            onOpenLicenses: {
                if let licensesURL {
                    NSWorkspace.shared.open(licensesURL)
                }
            },
            onOpenSource: {
                NSWorkspace.shared.open(Legal.sourceURL)
            }
        )
        .onAppear {
            Task { await settings?.refresh() }
        }
    }

    /// Sélecteur de dossier : dossiers seulement, un seul choix, création permise, ouvert sur le dossier courant.
    /// `nil` si l'utilisateur annule.
    @MainActor
    private static func pickModelsDirectory(current: String?) -> String? {
        // L'app est en mode accessoire : sans cela le sélecteur reste derrière les autres fenêtres.
        NSApplication.shared.activate(ignoringOtherApps: true)
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = false
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.prompt = "Choisir"
        panel.message = "Choisissez le dossier qui contient les modèles."
        if let current {
            panel.directoryURL = URL(fileURLWithPath: current, isDirectory: true)
        }
        guard panel.runModal() == .OK, let url = panel.url else {
            return nil
        }
        return url.path
    }

    /// Valeurs de la section « Réglages », tant que le store existe.
    private func settingsPanel(_ store: SettingsStore?) -> SettingsPanel? {
        guard let store else {
            return nil
        }
        return SettingsPanel(
            launchAtLogin: store.launchAtLogin,
            autoload: store.autoload,
            published: store.published,
            modelsDir: store.modelsDir,
            apiKey: store.apiKey,
            needsRestart: store.needsRestart,
            lastError: store.lastError,
            isUnreachable: store.isUnreachable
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
