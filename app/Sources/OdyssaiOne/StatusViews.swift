import OneKit
import SwiftUI

/// Icône de la barre de menus : suit le tableau de bord, et l'alerte quand le processus est en panne.
struct MenuBarLabel: View {
    let engine: EngineHost

    var body: some View {
        Image(systemName: symbolName)
            .accessibilityLabel("Odyssai-one")
    }

    private var symbolName: String {
        if case .failed = engine.state {
            return "exclamationmark.triangle"
        }
        return engine.dashboardModel?.dashboard.symbolName ?? "circle.hexagongrid"
    }
}

/// Quand le processus ne tourne pas : sa sortie d'erreur et le bouton de relance, s'il est en panne.
struct EngineStatusView: View {
    let engine: EngineHost

    var body: some View {
        if case .failed(let stderr) = engine.state {
            VStack(alignment: .leading, spacing: 6) {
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

/// Une ligne « libellé — valeur ». La valeur est tronquée au milieu, avec son texte complet en info-bulle.
struct InfoRow: View {
    let label: String
    let value: String
    var monospaced = false

    var body: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(label)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: 64, alignment: .leading)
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

/// Les événements récents, le plus récent en haut, dans une zone défilante.
struct ActivityList: View {
    let events: [ActivityEvent]

    var body: some View {
        if events.isEmpty {
            Text("Aucune activité")
                .font(.caption)
                .foregroundStyle(.secondary)
        } else {
            ScrollView {
                LazyVStack(alignment: .leading, spacing: 4) {
                    ForEach(events) { event in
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
            .frame(height: 160)
        }
    }
}

extension EngineState {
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
