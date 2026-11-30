import AppKit
import Foundation
import OneKit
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

        // Langue des textes : fr par défaut ; `en` pour les captures anglaises (à écrire dans un autre dossier).
        guard CommandLine.arguments.count == 2 || CommandLine.arguments.count == 3 else {
            fail("usage : OneSnapshot <dossier de sortie> [fr|en]")
        }
        if CommandLine.arguments.count == 3 {
            switch CommandLine.arguments[2] {
            case "fr": Copy.setLanguage(.fr)
            case "en": Copy.setLanguage(.en)
            default: fail("langue inconnue : \(CommandLine.arguments[2]) (fr ou en)")
            }
        }
        let directory = URL(fileURLWithPath: CommandLine.arguments[1], isDirectory: true)
        do {
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            for snapshot in Snapshot.all {
                for dark in [false, true] {
                    let name = dark ? "\(snapshot.name)-dark" : snapshot.name
                    let url = directory.appendingPathComponent("\(name).png")
                    try render(snapshot, dark: dark, to: url)
                    print(url.path)
                }
            }
        } catch {
            fail("échec du rendu : \(error)")
        }
        exit(0)
    }

    /// Rend une vue dans une fenêtre hors écran, à sa largeur, et écrit le PNG. La hauteur vient de la mise en page.
    @MainActor
    private static func render(_ snapshot: Snapshot, dark: Bool, to url: URL) throws {
        let appearance = NSAppearance(named: dark ? .darkAqua : .aqua)
        let view = snapshot.view
            .background(Color(nsColor: .windowBackgroundColor))
            .environment(\.colorScheme, dark ? .dark : .light)

        // Hauteur fixe (fenêtres) ou calculée par la mise en page (menus, feuilles).
        let fixedHeight = snapshot.height
        let host = NSHostingView(rootView: view)
        host.frame = NSRect(x: 0, y: 0, width: snapshot.width, height: fixedHeight ?? 100)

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

        let height = fixedHeight ?? ceil(host.fittingSize.height)
        guard height > 0 else {
            throw SnapshotError.renderFailed(snapshot.name)
        }
        window.setContentSize(NSSize(width: snapshot.width, height: height))
        host.frame = NSRect(x: 0, y: 0, width: snapshot.width, height: height)
        window.orderBack(nil)

        host.layoutSubtreeIfNeeded()
        // Laisse tourner la boucle d'événements : SwiftUI finalise la mise en page et les contrôles natifs.
        RunLoop.main.run(until: Date().addingTimeInterval(0.2))
        host.layoutSubtreeIfNeeded()
        // Une mesure faite pendant la mise en page (préférences de hauteur) peut changer la hauteur : on recale.
        // Sans hauteur fixe seulement : une fenêtre garde sa taille de référence.
        let settled = fixedHeight == nil ? ceil(host.fittingSize.height) : height
        if settled > 0, settled != height {
            window.setContentSize(NSSize(width: snapshot.width, height: settled))
            host.frame = NSRect(x: 0, y: 0, width: snapshot.width, height: settled)
            RunLoop.main.run(until: Date().addingTimeInterval(0.2))
            host.layoutSubtreeIfNeeded()
        }

        guard let bitmap = host.bitmapImageRepForCachingDisplay(in: host.bounds) else {
            throw SnapshotError.renderFailed(snapshot.name)
        }
        host.cacheDisplay(in: host.bounds, to: bitmap)
        window.orderOut(nil)

        guard let png = bitmap.representation(using: .png, properties: [:]), !png.isEmpty else {
            throw SnapshotError.encodeFailed(snapshot.name)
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
