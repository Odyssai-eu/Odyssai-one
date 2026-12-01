import AppKit
import OneKit
import OneUI
import SwiftUI

/// Lien entre l'état observable (`EngineHost`, `CommandCenter`, stores) et `DashboardWindowView`, qui ne lit que des valeurs.
/// La fenêtre « Tableau de bord » pilote les stores qu'elle affiche : modèles et grappe tournent tant qu'elle est ouverte.
struct DashboardContainer: View {
    let engine: EngineHost
    let language: LanguageStore

    var body: some View {
        let commands = engine.commands
        let replica = engine.replicaStore
        let settings = engine.settings
        let models = engine.models
        let licensesURL = Legal.licensesURL(resourceURL: Bundle.main.resourceURL, fileExists: {
            FileManager.default.fileExists(atPath: $0)
        })
        DashboardWindowView(
            engine: engine.state,
            dashboard: engine.dashboardModel?.dashboard,
            events: engine.dashboardModel?.events ?? [],
            version: AppVersion.display(info: Bundle.main.infoDictionary),
            appIcon: Image(nsImage: NSApplication.shared.applicationIconImage),
            commandError: commands?.lastError ?? engine.setupError,
            busy: (commands?.isBusy ?? false) || engine.isEnteringReplica,
            models: modelsPanel(models),
            replica: replicaPanel(replica),
            settings: settingsPanel(settings),
            licensesAvailable: licensesURL != nil,
            language: language.choice,
            onLanguage: { language.setChoice($0) },
            onCommand: { command in
                Task { await commands?.perform(command) }
            },
            onUnloadEmbeddings: {
                Task { await commands?.unloadEmbeddings() }
            },
            onMode: { mode in
                Task { await commands?.setMode(mode) }
            },
            onRestart: { engine.restart() },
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
            onBatch: { enabled in
                Task {
                    await settings?.setBatch(enabled)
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
            onPasteKey: { key in
                Task {
                    await settings?.setApiKey(key)
                    await settings?.refresh()
                }
            },
            onClearKey: {
                Task {
                    await settings?.clearApiKey()
                    await settings?.refresh()
                }
            },
            onSettingsRestart: {
                Task { await settings?.restartEngine() }
            },
            onOpenLicenses: {
                if let licensesURL {
                    NSWorkspace.shared.open(licensesURL)
                }
            },
            onOpenSource: {
                NSWorkspace.shared.open(Legal.sourceURL)
            },
            onModelSearch: { text in models?.search = text },
            onOpenModelsFolder: {
                if let path = models?.modelsDir {
                    NSWorkspace.shared.open(URL(fileURLWithPath: path, isDirectory: true))
                }
            },
            onLoadModel: { id in
                Task { await models?.load(id: id) }
            },
            onConfirmPrompt: {
                Task { await models?.confirmPrompt() }
            },
            onDismissPrompt: { models?.dismissPrompt() }
        )
        .onAppear {
            models?.start()
            engine.dashboardDidAppear()
            Task { await settings?.refresh() }
        }
        .onDisappear {
            models?.stop()
            engine.dashboardDidDisappear()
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
        panel.prompt = Copy.choosePanel
        panel.message = Copy.choosePanelMessage
        if let current {
            panel.directoryURL = URL(fileURLWithPath: current, isDirectory: true)
        }
        guard panel.runModal() == .OK, let url = panel.url else {
            return nil
        }
        return url.path
    }

    /// Valeurs de l'onglet Modèles, tant que le store existe ; sans store, « Moteur injoignable ».
    private func modelsPanel(_ store: ModelsStore?) -> ModelsPanel {
        ModelsPanel(
            rows: store?.rows ?? [],
            search: store?.search ?? "",
            modelsDir: store?.modelsDir,
            isUnreachable: store?.isUnreachable ?? true,
            prompt: store?.prompt
        )
    }

    /// Valeurs de la section « Réglages », tant que le store existe.
    private func settingsPanel(_ store: SettingsStore?) -> SettingsPanel? {
        guard let store else {
            return nil
        }
        return SettingsPanel(
            launchAtLogin: store.launchAtLogin,
            autoload: store.autoload,
            batch: store.batch,
            batchLocked: !Commands.canChangeBatch(for: engine.dashboardModel?.dashboard.state),
            published: store.published,
            modelsDir: store.modelsDir,
            apiKey: store.apiKey,
            needsRestart: store.needsRestart,
            lastError: store.lastError,
            isUnreachable: store.isUnreachable
        )
    }

    /// Valeurs de l'onglet Grappe, seulement quand le serveur est en mode replica.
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
            needsRestart: store.needsRestart,
            roleLocked: !Commands.canChangeRole(for: engine.dashboardModel?.dashboard.state)
        )
    }
}
