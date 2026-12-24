import AppKit
import OneKit
import SwiftUI

/// Tile button drawn by SwiftUI (icon + label), which follows the light or dark appearance.
/// Disabled: dimmed.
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

/// Row of the four commands: icon and short label. Each button is active only if the command
/// makes sense in the current state and no command is in progress.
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

/// Mode selector, native segmented control. Disabled when a model is loaded or loading, or during
/// a command; the selected segment is the one from the server state.
struct ModeSelector: View {
    let state: ServerState?
    let busy: Bool
    let onMode: (String) -> Void

    /// Computed on each render: the titles follow the current language.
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

/// Quit button styled like a menu item: text on the left, ⌘Q shortcut in secondary color on the right.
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

/// Copy button: copy icon, checkmark for 1.5 s. Copies `value` to the clipboard; disabled if empty.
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

/// Endpoint, with a copy icon aligned on its row.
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
