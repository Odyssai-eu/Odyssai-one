import AppKit
import OneKit
import SwiftUI

@main
struct OdyssaiOneApp: App {
    @NSApplicationDelegateAdaptor(AppDelegate.self) private var appDelegate

    var body: some Scene {
        MenuBarExtra {
            MenuContentView()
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
    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApplication.shared.setActivationPolicy(.accessory)
    }
}

private struct MenuContentView: View {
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
