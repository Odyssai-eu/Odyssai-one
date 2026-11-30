import AppKit
import Foundation
import Observation
import OneKit
import SwiftUI

@main
struct OdyssaiOneApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        MenuBarExtra {
            MenuContainer(engine: appDelegate.engine, language: appDelegate.language)
        } label: {
            MenuBarLabel(engine: appDelegate.engine)
        }
        .menuBarExtraStyle(.window)

        Window("Odyssai-one", id: "dashboard") {
            DashboardContainer(engine: appDelegate.engine, language: appDelegate.language)
        }
        .defaultSize(width: 960, height: 640)
        .defaultPosition(.center)
        .windowResizability(.contentMinSize)
    }
}

/// Pas de fenêtre principale ni d'icône de Dock : l'app vit uniquement dans la barre de menus.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let engine = EngineHost()
    /// Langue de l'interface : écrite dans `Copy` à chaque changement, lue par les deux fenêtres.
    let language = LanguageStore(apply: { Copy.setLanguage($0) })
    private var signalSources: [DispatchSourceSignal] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.accessory)
        engine.start()
        installSignalHandlers()
    }

    /// Quitter passe par ici : le serveur s'arrête avant que l'app sorte. L'arrêt est bloquant : AppKit
    /// attend une réponse dans une boucle imbriquée où une tâche `@MainActor` ne serait jamais exécutée.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        engine.stopForQuit()
        return .terminateNow
    }

    /// `pkill` et Ctrl-C n'empruntent pas `applicationShouldTerminate` : on les ramène au même chemin.
    private func installSignalHandlers() {
        for signalNumber in [SIGTERM, SIGINT] {
            _ = signal(signalNumber, SIG_IGN)
            let source = DispatchSource.makeSignalSource(signal: signalNumber, queue: .main)
            source.setEventHandler {
                MainActor.assumeIsolated {
                    NSApplication.shared.terminate(nil)
                }
            }
            source.resume()
            signalSources.append(source)
        }
    }
}

/// Propriétaire du processus serveur, observé par le menu. Garde aussi l'échec de résolution du moteur.
/// Le tableau de bord (`dashboardModel`) n'existe que tant que le processus est `running`.
@MainActor
@Observable
final class EngineHost {
    private(set) var process: EngineProcess?
    private(set) var launchFailure: String?
    private(set) var dashboardModel: DashboardModel?
    /// Commandes du menu : existent tant que le tableau de bord existe.
    private(set) var commands: CommandCenter?
    /// Modèles (onglet du tableau de bord) : existe dès que le processus a été lancé (son port est alors connu).
    private(set) var models: ModelsStore?
    /// État de la grappe : existe tant que le tableau de bord existe ; sondé seulement en mode replica.
    private(set) var replicaStore: ReplicaStore?
    /// Dernier échec du passage en mode replica, effacé après quelques secondes.
    private(set) var setupError: String?
    /// Passage en mode replica en cours (les commandes du menu attendent).
    private(set) var isEnteringReplica = false
    /// Réglages (lancement au démarrage, chargement, publication, clé) : existe tant que le processus existe.
    private(set) var settings: SettingsStore?
    /// Fenêtre du tableau de bord ouverte : la grappe n'est sondée que dans ce cas.
    @ObservationIgnored private(set) var isDashboardOpen = false
    @ObservationIgnored private var setupErrorTask: Task<Void, Never>?

    init() {
        observeDashboard()
        observeReplicaMode()
    }

    var state: EngineState {
        if let process {
            return process.state
        }
        if let launchFailure {
            return .failed(launchFailure)
        }
        return .stopped
    }

    func start(environment: [String: String] = ProcessInfo.processInfo.environment,
               resourceURL: URL? = Bundle.main.resourceURL) {
        guard process == nil else {
            return
        }
        let location: EngineLocation
        switch EngineLocation.resolve(resourceURL: resourceURL, environment: environment,
                                      fileExists: { FileManager.default.fileExists(atPath: $0) }) {
        case .success(let found):
            location = found
        case .failure(.missing(let what)):
            launchFailure = Copy.engineNotFound(what)
            return
        }
        let engine = EngineProcess(location: location, port: Self.port(from: environment))
        launchFailure = nil
        process = engine
        models = ModelsStore(client: EngineClient(baseURL: engine.baseURL, timeout: 10))
        settings = SettingsStore(
            client: EngineClient(baseURL: engine.baseURL, timeout: 10),
            loginItem: SystemLoginItem(),
            restart: { await engine.restart() }
        )
        engine.start()
    }

    /// Relance le serveur. Sans processus (échec de résolution), retente la résolution.
    func restart() {
        guard let process else {
            start()
            return
        }
        Task { await process.restart() }
    }

    /// Passe en mode replica : confirmation faite par l'utilisateur, puis séquence complète (clé, publication,
    /// mode, redémarrage du moteur). Un échec s'affiche dans le menu.
    func enterReplicaMode() {
        guard let process, !isEnteringReplica else {
            return
        }
        isEnteringReplica = true
        let client = EngineClient(baseURL: process.baseURL, timeout: 10)
        Task {
            defer { isEnteringReplica = false }
            do {
                try await ReplicaSetup.enterReplicaMode(client: client, restart: { await process.restart() })
            } catch {
                showSetupError(CommandCenter.message(for: error))
            }
        }
    }

    private func showSetupError(_ message: String) {
        setupError = message
        setupErrorTask?.cancel()
        setupErrorTask = Task { [weak self] in
            try? await Task.sleep(for: .seconds(5))
            guard !Task.isCancelled else {
                return
            }
            self?.setupError = nil
        }
    }

    /// La fenêtre du tableau de bord s'ouvre : ses stores démarrent, la grappe se sonde si le mode s'y prête.
    func dashboardDidAppear() {
        isDashboardOpen = true
        syncReplica()
    }

    /// La fenêtre du tableau de bord se ferme : la grappe cesse d'être sondée.
    func dashboardDidDisappear() {
        isDashboardOpen = false
        syncReplica()
    }

    func stopForQuit() {
        dashboardModel?.stop()
        dashboardModel = nil
        commands = nil
        replicaStore?.stop()
        replicaStore = nil
        models?.stop()
        models = nil
        settings = nil
        process?.stopForQuit()
    }

    static func port(from environment: [String: String]) -> Int {
        guard let raw = environment["ODYSSAI_ONE_PORT"], let value = Int(raw), (1...65535).contains(value) else {
            return 8686
        }
        return value
    }

    /// Réagit à chaque changement d'état du processus, puis se réarme.
    private func observeDashboard() {
        withObservationTracking {
            _ = state
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.syncDashboard()
                self?.observeDashboard()
            }
        }
    }

    /// Sondage de la grappe : actif seulement quand le tableau de bord est ouvert et que le serveur est en mode replica.
    private func observeReplicaMode() {
        withObservationTracking {
            _ = dashboardModel?.dashboard.state?.mode
        } onChange: { [weak self] in
            Task { @MainActor [weak self] in
                self?.syncReplica()
                self?.observeReplicaMode()
            }
        }
    }

    private func syncReplica() {
        if isDashboardOpen, dashboardModel?.dashboard.state?.mode == "replica" {
            replicaStore?.start()
        } else {
            replicaStore?.stop()
        }
    }

    /// Tableau de bord actif quand le processus tourne, arrêté dès qu'il ne tourne plus.
    private func syncDashboard() {
        guard let process, process.state == .running else {
            dashboardModel?.stop()
            dashboardModel = nil
            commands = nil
            replicaStore?.stop()
            replicaStore = nil
            return
        }
        guard dashboardModel == nil else {
            return
        }
        let model = DashboardModel(client: EngineClient(baseURL: process.baseURL))
        model.start()
        dashboardModel = model
        // Les commandes ont un délai plus long que les lectures d'état : un arrêt ou un déchargement peut prendre du temps.
        commands = CommandCenter(client: EngineClient(baseURL: process.baseURL, timeout: 10), dashboard: model)
        replicaStore = ReplicaStore(client: EngineClient(baseURL: process.baseURL, timeout: 10))
        syncReplica()
    }
}
