import AppKit
import Foundation
import OneUI
import SwiftUI

/// Écrit un PNG par scénario, en clair puis en sombre (suffixe `-dark`). Sort 0 si tout s'écrit, 1 sinon.
/// Le rendu passe par une vraie vue AppKit (`NSHostingView`) dans une fenêtre hors écran : les contrôles
/// natifs (sélecteur segmenté, boutons bordés) et les zones défilantes sont donc dessinés comme à l'écran.
@main
enum OneSnapshot {
    @MainActor
    static func main() {
        _ = NSApplication.shared
        NSApplication.shared.setActivationPolicy(.accessory)

        guard CommandLine.arguments.count == 2 else {
            fail("usage : OneSnapshot <dossier de sortie>")
        }
        let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            for scenario in Scenario.all {
                for dark in [false, true] {
                    let name = dark ? "\(scenario.name)-dark" : scenario.name
                    let url = directory.appendingPathComponent("\(name).png")
                    try render(scenario, dark: dark, to: url)
                    print(url.path)
                }
            }
        } catch {
            fail("échec du rendu : \(error)")
        }
        exit(0)
    }

    /// Largeur du menu : fixée par `MenuView` (320 points). La hauteur vient de la mise en page.
    private static let menuWidth: CGFloat = 320

    @MainActor
    private static func render(_ scenario: Scenario, dark: Bool, to url: URL) throws {
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        let view = MenuView(
            engine: scenario.engine,
            dashboard: scenario.dashboard,
            events: scenario.events,
            version: "0.1.0 (1)",
            commandError: scenario.commandError,
            busy: false,
            onCommand: { _ in },
            onMode: { _ in },
            onRestart: {},
            onQuit: {}
        )
        .background(Color(nsColor: .windowBackgroundColor))
        .environment(\.colorScheme, dark ? .dark : .light)

        let host = NSHostingView(rootView: view)
        host.frame = NSRect(x: 0, y: 0, width: menuWidth, height: 100)

        // Fenêtre sans bordure, hors écran, jamais active : elle sert seulement à faire tourner la mise en page.
        let window = NSWindow(
            contentRect: host.frame,
            styleMask: [.borderless],
            backing: .buffered,
            defer: false
        )
        window.isReleasedWhenClosed = false
        window.isOpaque = true
        window.appearance = appearance
        window.backgroundColor = .windowBackgroundColor
        window.setFrameOrigin(NSPoint(x: -20_000, y: -20_000))
        window.contentView = host

        let height = ceil(host.fittingSize.height)
        guard height > 0 else {
            throw SnapshotError.renderFailed(scenario.name)
        }
        window.setContentSize(NSSize(width: menuWidth, height: height))
        host.frame = NSRect(x: 0, y: 0, width: menuWidth, height: height)
        window.orderBack(nil)

        host.layoutSubtreeIfNeeded()
        // Laisse tourner la boucle d'événements : SwiftUI finalise la mise en page et les contrôles natifs.
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        host.layoutSubtreeIfNeeded()

        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
            throw SnapshotError.renderFailed(scenario.name)
        }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        window.orderOut(nil)

        guard let png = bitmap.representation(using: .png, properties: [:]), !png.isEmpty else {
            throw SnapshotError.encodeFailed(scenario.name)
        }
        try png.write(to: url)
    }

    private static func fail(_ message: String) -> Never {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        exit(1)
    }
}

enum SnapshotError: Error {
    case renderFailed(String)
    case encodeFailed(String)
}
