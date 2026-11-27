import AppKit
import OneKit
import SwiftUI

/// Contenu du menu de la barre : en-tête, tableau de bord (ou état du processus), activité, Quitter.
struct MenuView: View {
    let engine: EngineHost

    private var versionText: String {
        AppVersion.display(info: Bundle.main.infoDictionary)
    }

    /// Pastille et libellé : ceux du tableau de bord quand il est actif, sinon ceux du processus.
    private var status: (text: String, tint: Color) {
        if engine.state == .running, let model = engine.dashboardModel {
            return (model.dashboard.statusText, model.dashboard.health.tint)
        }
        return (engine.state.label, engine.state.tint)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if engine.state == .running, let model = engine.dashboardModel {
                DashboardView(model: model)
            } else {
                EngineStatusView(engine: engine)
            }
            Divider()
            Button("Quitter Odyssai-one") {
                NSApplication.shared.terminate(nil)
            }
            .keyboardShortcut("q", modifiers: .command)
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
                Text(versionText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 6) {
                Image(systemName: "circle.fill")
                    .font(.caption)
                    .foregroundStyle(status.tint)
                Text(status.text)
                    .font(.caption)
            }
        }
    }
}

/// Lignes d'information et activité récente, quand le serveur tourne.
struct DashboardView: View {
    let model: DashboardModel

    var body: some View {
        let dashboard = model.dashboard
        VStack(alignment: .leading, spacing: 6) {
            InfoRow(label: "Mode", value: dashboard.modeText)
            InfoRow(label: "Modèle", value: dashboard.modelText)
            Text(dashboard.queueText)
                .font(.caption)
            InfoRow(label: "Débit", value: dashboard.tpsText)
            Text(dashboard.memoryText)
                .font(.caption)
            InfoRow(label: "Endpoint", value: dashboard.endpointText, monospaced: true)
            if let error = dashboard.errorText {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .lineLimit(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            Divider()
            Text("Activité")
                .font(.subheadline.bold())
            ActivityList(events: model.events)
        }
    }
}
