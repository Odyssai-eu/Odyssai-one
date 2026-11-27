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
            MenuContentView(engine: appDelegate.engine)
        } label: {
            Image(systemName: "circle.hexagongrid.fill")
                .accessibilityLabel("Odyssai-one")
        }
        .menuBarExtraStyle(.window)
    }
}

/// Pas de fenêtre principale ni d'icône de Dock : l'app vit uniquement dans la barre de menus.
@MainActor
final class AppDelegate: NSObject, NSApplicationDelegate {
    let engine = EngineHost()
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
@MainActor
@Observable
final class EngineHost {
    private(set) var process: EngineProcess?
    private(set) var launchFailure: String?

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
            launchFailure = "Moteur introuvable : \(what)"
            return
        }
        let engine = EngineProcess(location: location, port: Self.port(from: environment))
        launchFailure = nil
        process = engine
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

    func stopForQuit() {
        process?.stopForQuit()
    }

    static func port(from environment: [String: String]) -> Int {
        guard let raw = environment["ODYSSAI_ONE_PORT"], let value = Int(raw), (1...65535).contains(value) else {
            return 8686
        }
        return value
    }
}

private struct MenuContentView: View {
    let engine: EngineHost

    private var versionText: String {
        AppVersion.display(info: Bundle.main.infoDictionary)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text("Odyssai-one")
                .font(.headline)
            Text(versionText)
                .font(.caption)
                .foregroundStyle(.secondary)
            EngineStatusView(engine: engine)
            Divider()
            Button("Quitter Odyssai-one") {
                NSApplication.shared.terminate(nil)
            }
            .keyboardShortcut("q", modifiers: .command)
        }
        .padding(12)
        .frame(width: 300, alignment: .leading)
    }
}

private struct EngineStatusView: View {
    let engine: EngineHost

    var body: some View {
        let state = engine.state
        VStack(alignment: .leading, spacing: 6) {
            HStack(spacing: 6) {
                Image(systemName: "circle.fill")
                    .font(.caption)
                    .foregroundStyle(state.tint)
                Text(state.label)
                    .font(.caption)
            }
            if case .failed(let stderr) = state {
                ScrollView {
                    Text(stderr)
                        .font(.caption2.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 120)
                Button("Relancer le serveur") {
                    engine.restart()
                }
            }
        }
    }
}

private extension EngineState {
    var label: String {
        switch self {
        case .stopped: "Arrêté"
        case .starting: "Démarrage…"
        case .running: "En service"
        case .restarting: "Redémarrage…"
        case .failed: "En panne"
        }
    }

    var tint: Color {
        switch self {
        case .stopped: .gray
        case .starting, .restarting: .orange
        case .running: .green
        case .failed: .red
        }
    }
}
