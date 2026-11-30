import AppKit
import OneKit
import SwiftUI

/// Bouton en tuile dessinée par SwiftUI (icône + libellé), qui suit l'apparence claire ou sombre.
/// Désactivé : estompé.
struct BoxButtonStyle: ButtonStyle {
    @Environment(\.isEnabled) private var isEnabled

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .padding(.horizontal, 8)
            .padding(.vertical, 5)
            .frame(maxWidth: .infinity)
            .background(
                RoundedRectangle(cornerRadius: 6)
                    .fill(Color.primary.opacity(configuration.isPressed ? 0.18 : 0.08))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color.primary.opacity(0.2), lineWidth: 1)
            )
            .contentShape(RoundedRectangle(cornerRadius: 6))
            .opacity(isEnabled ? 1 : 0.4)
    }
}

/// Rangée des quatre commandes : icône et libellé court. Chaque bouton n'est actif que si la commande
/// a un sens dans l'état courant et qu'aucune commande n'est en cours.
struct CommandRow: View {
    let available: Set<Command>
    let busy: Bool
    let onCommand: (Command) -> Void

    var body: some View {
        HStack(spacing: 6) {
            ForEach(Command.allCases, id: \.self) { command in
                Button {
                    onCommand(command)
                } label: {
                    VStack(spacing: 3) {
                        Image(systemName: Commands.symbol(for: command))
                            .font(.body)
                        Text(Commands.label(for: command))
                            .font(.caption2)
                            .lineLimit(1)
                            .minimumScaleFactor(0.8)
                    }
                }
                .buttonStyle(BoxButtonStyle())
                .disabled(busy || !available.contains(command))
                .help(Commands.label(for: command))
            }
        }
    }
}

/// Sélecteur de mode, contrôle segmenté natif. Désactivé quand un modèle est chargé ou en chargement, ou pendant
/// une commande ; le segment choisi est celui de l'état du serveur.
struct ModeSelector: View {
    let state: ServerState?
    let busy: Bool
    let onMode: (String) -> Void

    /// Calculé à chaque rendu : les titres suivent la langue courante.
    private static var modes: [(value: String, title: String)] {
        [
            ("normal", Copy.modeNormal),
            ("replica", Copy.modeReplica),
            ("decision", Copy.modeDecision),
        ]
    }

    var body: some View {
        let canChange = Commands.canChangeMode(for: state)
        let current = state?.mode ?? ""
        Picker(Copy.mode, selection: Binding(
            get: { current },
            set: { value in
                if value != current {
                    onMode(value)
                }
            }
        )) {
            ForEach(Self.modes, id: \.value) { mode in
                Text(mode.title).tag(mode.value)
            }
        }
        .pickerStyle(.segmented)
        .labelsHidden()
        .disabled(busy || !canChange)
        .help(canChange ? Copy.serverMode : Copy.unloadToChangeMode)
    }
}

/// Bouton Quitter façon élément de menu : texte à gauche, raccourci ⌘Q en couleur secondaire à droite.
struct QuitRow: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack {
                Text(Copy.quitApp)
                Spacer()
                Text("⌘Q")
                    .foregroundStyle(.secondary)
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
        .keyboardShortcut("q", modifiers: .command)
    }
}

/// Bouton de copie : icône de copie, coche pendant 1,5 s. Copie `value` dans le presse-papiers ; désactivé si vide.
struct CopyButton: View {
    let value: String
    let help: String
    @State private var copied = false

    var body: some View {
        Button {
            let pasteboard = NSPasteboard.general
            pasteboard.clearContents()
            pasteboard.setString(value, forType: .string)
            copied = true
        } label: {
            Image(systemName: copied ? "checkmark" : "doc.on.doc")
        }
        .buttonStyle(.borderless)
        .fixedSize()
        .disabled(value.isEmpty)
        .help(help)
        .task(id: copied) {
            guard copied else {
                return
            }
            try? await Task.sleep(for: .seconds(1.5))
            copied = false
        }
    }
}

/// Endpoint, avec une icône de copie alignée sur sa ligne.
struct EndpointRow: View {
    let text: String
    let endpoint: String

    var body: some View {
        HStack(alignment: .center, spacing: 6) {
            InfoRow(label: Copy.endpoint, value: text, monospaced: true)
            CopyButton(value: endpoint, help: Copy.copyEndpoint)
        }
    }
}
