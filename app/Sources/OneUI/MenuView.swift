import OneKit
import SwiftUI

/// Menu bar menu: the essentials (name, state, model, throughput, endpoint), the error text,
/// the dashboard button and Quit. Everything else lives in the "Dashboard" window.
/// The view reads no observable object: data comes in via parameters, actions go out via closures.
public struct MenuView: View {
    /// Server process (starting, running, failure…).
    public var engine: EngineState
    /// Dashboard, present when the server is running (even if unreachable: `state` is then nil).
    public var dashboard: Dashboard?
    public var version: String
    /// Opens the "Dashboard" window.
    public var onOpenDashboard: () -> Void
    /// Restarts the server (failure button).
    public var onRestart: () -> Void
    public var onQuit: () -> Void

    public init(
        engine: EngineState,
        dashboard: Dashboard?,
        version: String,
        onOpenDashboard: @escaping () -> Void,
        onRestart: @escaping () -> Void,
        onQuit: @escaping () -> Void
    ) {
        self.engine = engine
        self.dashboard = dashboard
        self.version = version
        self.onOpenDashboard = onOpenDashboard
        self.onRestart = onRestart
        self.onQuit = onQuit
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if let dashboard {
                // One label column for all rows: wider when an activity row is present.
                let labelWidth: CGFloat = dashboard.isRunning ? 96 : 64
                VStack(alignment: .leading, spacing: 6) {
                    InfoRow(label: Copy.model, value: dashboard.modelText, labelWidth: labelWidth)
                    if let draft = dashboard.draftText {
                        InfoRow(label: Copy.drafter, value: draft, labelWidth: labelWidth)
                    }
                    if let attribution = dashboard.attributionText {
                        AttributionText(attribution)
                    }
                    if let embeddings = dashboard.embeddingsSummaryText {
                        InfoRow(label: Copy.embeddings, value: embeddings, labelWidth: labelWidth)
                    }
                    InfoRow(label: Copy.throughput, value: dashboard.throughputText, labelWidth: labelWidth)
                    if let prefill = dashboard.prefillText {
                        InfoRow(label: Copy.livePrefill, value: prefill, labelWidth: labelWidth)
                    }
                    if let generation = dashboard.generationText {
                        InfoRow(label: Copy.liveGeneration, value: generation, labelWidth: labelWidth)
                    }
                    if let waiting = dashboard.waitingText {
                        InfoRow(label: Copy.liveWaiting, value: waiting, labelWidth: labelWidth)
                    }
                    EndpointRow(text: dashboard.endpointText, endpoint: dashboard.state?.endpoint ?? "")
                }
                if let error = dashboard.errorText {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            } else {
                EngineStatusView(state: engine, onRestart: onRestart)
            }
            Button(action: onOpenDashboard) {
                Text(Copy.openDashboard)
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            Divider()
            QuitRow(action: onQuit)
        }
        .padding(12)
        .frame(width: 320, alignment: .leading)
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text("Odyssai-one")
                    .font(.headline)
                Spacer()
                Text(version)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 6) {
                if dashboard?.isRunning == true {
                    PulsingDot(tint: status.tint)
                } else {
                    Image(systemName: "circle.fill")
                        .font(.caption)
                        .foregroundStyle(status.tint)
                }
                Text(status.text)
                    .font(.caption)
            }
        }
    }

    /// Badge and label: those of the dashboard when it is present, otherwise those of the process.
    /// During a request, the label counts the requests in progress.
    private var status: (text: String, tint: Color) {
        if let dashboard {
            let text = dashboard.isRunning ? dashboard.runningTitle : dashboard.statusText
            return (text, dashboard.health.tint)
        }
        return (engine.label, engine.tint)
    }
}
