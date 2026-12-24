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

/// No main window and no Dock icon: the app lives only in the menu bar.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let engine = EngineHost()
    /// Interface language: written to `Copy` on every change, read by both windows.
    let language = LanguageStore(apply: { Copy.setLanguage($0) })
    private var signalSources: [DispatchSourceSignal] = []

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.accessory)
        engine.start()
        installSignalHandlers()
    }

    /// Quitting goes through here: the server stops before the app exits. The stop is blocking: AppKit
    /// waits for a reply in a nested loop where a `@MainActor` task would never run.
    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        engine.stopForQuit()
        return .terminateNow
    }

    /// `pkill` and Ctrl-C do not go through `applicationShouldTerminate`: we route them to the same path.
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

/// Owner of the server process, observed by the menu. Also keeps the engine resolution failure.
/// The dashboard (`dashboardModel`) only exists while the process is `running`.
@MainActor
@Observable
final class EngineHost {
    private(set) var process: EngineProcess?
    private(set) var launchFailure: String?
    private(set) var dashboardModel: DashboardModel?
    /// Menu commands: exist as long as the dashboard exists.
    private(set) var commands: CommandCenter?
    /// Models (dashboard tab): exists as soon as the process has been launched (its port is then known).
    private(set) var models: ModelsStore?
    /// Cluster state: exists as long as the dashboard exists; probed only in replica mode.
    private(set) var replicaStore: ReplicaStore?
    /// Last failure when switching to replica mode, cleared after a few seconds.
    private(set) var setupError: String?
    /// Switching to replica mode in progress (menu commands wait).
    private(set) var isEnteringReplica = false
    /// Settings (launch at startup, loading, publishing, key): exist as long as the process exists.
    private(set) var settings: SettingsStore?
    /// Dashboard window open: the cluster is probed only in that case.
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

    /// Restarts the server. Without a process (resolution failure), retries resolution.
    func restart() {
        guard let process else {
            start()
            return
        }
        Task { await process.restart() }
    }

    /// Switches to replica mode: confirmation given by the user, then the full sequence (key, publication,
    /// mode, engine restart). A failure is shown in the menu.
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

    /// The dashboard window opens: its stores start, the cluster is probed if the mode allows it.
    func dashboardDidAppear() {
        isDashboardOpen = true
        syncReplica()
    }

    /// The dashboard window closes: the cluster is no longer probed.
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

    /// Reacts to each process state change, then re-arms itself.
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

    /// Cluster probe: active only when the dashboard is open and the server is in replica mode.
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

    /// Dashboard active while the process is running, stopped as soon as it is no longer running.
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
        // Commands have a longer timeout than state reads: a stop or unload can take a while.
        commands = CommandCenter(client: EngineClient(baseURL: process.baseURL, timeout: 10), dashboard: model)
        replicaStore = ReplicaStore(client: EngineClient(baseURL: process.baseURL, timeout: 10))
        syncReplica()
    }
}
