import OneKit
import SwiftUI

/// Menu bar icon, drawn from the SF Symbol name.
public struct MenuBarIcon: View {
    public let symbolName: String

    public init(symbolName: String) {
        self.symbolName = symbolName
    }

    public var body: some View {
        Image(systemName: symbolName)
            .accessibilityLabel("Odyssai-one")
    }
}

/// Dot that pulses while a request is running. A simple animation, with no shared state.
struct PulsingDot: View {
    let tint: Color
    @State private var dim = false

    var body: some View {
        Circle()
            .fill(tint)
            .frame(width: 8, height: 8)
            .opacity(dim ? 0.35 : 1)
            .animation(.easeInOut(duration: 0.8).repeatForever(autoreverses: true), value: dim)
            .onAppear { dim = true }
            .accessibilityHidden(true)
    }
}

/// When the process is not running: its error output and the restart button, if it has failed.
public struct EngineStatusView: View {
    public let state: EngineState
    public let onRestart: () -> Void

    public init(state: EngineState, onRestart: @escaping () -> Void) {
        self.state = state
        self.onRestart = onRestart
    }

    public var body: some View {
        if case .failed(let stderr) = state {
            VStack(alignment: .leading, spacing: 10) {
                ScrollView(.vertical) {
                    Text(stderr)
                        .font(.caption2.monospaced())
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                .frame(height: 120)
                HStack {
                    Button(Copy.restartEngine, action: onRestart)
                        .buttonStyle(.bordered)
                        .controlSize(.regular)
                    Spacer()
                }
            }
        }
    }
}

/// A "label — value" row. The value is truncated in the middle, with its full text in a tooltip.
struct InfoRow: View {
    let label: String
    let value: String
    var monospaced = false
    /// Width of the label column; wider for long labels (Prefill).
    var labelWidth: CGFloat = 64

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: labelWidth, alignment: .leading)
            Text(value)
                .font(monospaced ? .caption.monospaced() : .caption)
                .lineLimit(1)
                .truncationMode(.middle)
                .textSelection(.enabled)
                .help(value)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Recent events, most recent first, in a 160-point scrollable area.
struct ActivityList: View {
    static let height: CGFloat = 160
    static let visibleRows = 20

    let events: [ActivityEvent]

    var body: some View {
        if events.isEmpty {
            Text(Copy.noActivity)
                .font(.caption)
                .foregroundStyle(.secondary)
        } else {
            ScrollView(.vertical) {
                VStack(alignment: .leading, spacing: 4) {
                    ForEach(events.prefix(Self.visibleRows)) { event in
                        HStack(alignment: .firstTextBaseline, spacing: 8) {
                            Text(ActivityFormat.time(event.ts, timeZone: .current))
                                .font(.caption2.monospaced())
                                .foregroundStyle(.secondary)
                            Text(ActivityFormat.label(for: event))
                                .font(.caption)
                                .lineLimit(2)
                        }
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
            }
            .frame(height: Self.height)
        }
    }
}

extension EngineState {
    var label: String {
        switch self {
        case .stopped: Copy.engineStopped
        case .starting: Copy.engineStarting
        case .running: Copy.engineRunning
        case .restarting: Copy.engineRestarting
        case .failed: Copy.engineFailed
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

extension EngineHealth {
    var tint: Color {
        switch self {
        case .ready: .green
        case .busy: .blue
        case .loading, .suspended: .orange
        case .noModel: .gray
        case .unreachable, .error: .red
        }
    }
}

/// Credit required by a model's license ("Powered by ..."), always shown in full.
struct AttributionText: View {
    let text: String

    init(_ text: String) {
        self.text = text
    }

    var body: some View {
        Text(verbatim: text)
            .font(.caption)
            .foregroundStyle(.secondary)
            .fixedSize(horizontal: false, vertical: true)
            .textSelection(.enabled)
    }
}
