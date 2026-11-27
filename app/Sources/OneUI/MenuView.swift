import OneKit
import SwiftUI

/// Contenu du menu : en-tête, état, infos, commandes, mode, activité, Quitter. La vue ne lit aucun objet
/// observable : les données arrivent par paramètres, les actions repartent par fermetures.
public struct MenuView: View {
    /// Processus du serveur (démarrage, marche, panne…).
    public var engine: EngineState
    /// Tableau de bord, présent quand le serveur tourne (même si injoignable : `state` est alors nil).
    public var dashboard: Dashboard?
    public var events: [ActivityEvent]
    public var version: String
    /// Message de la dernière commande échouée.
    public var commandError: String?
    /// Une commande ou un changement de mode est en cours.
    public var busy: Bool
    public var onCommand: (Command) -> Void
    public var onMode: (String) -> Void
    public var onModels: () -> Void
    public var onRestart: () -> Void
    public var onQuit: () -> Void

    public init(
        engine: EngineState,
        dashboard: Dashboard?,
        events: [ActivityEvent],
        version: String,
        commandError: String?,
        busy: Bool,
        onCommand: @escaping (Command) -> Void,
        onMode: @escaping (String) -> Void,
        onModels: @escaping () -> Void,
        onRestart: @escaping () -> Void,
        onQuit: @escaping () -> Void
    ) {
        self.engine = engine
        self.dashboard = dashboard
        self.events = events
        self.version = version
        self.commandError = commandError
        self.busy = busy
        self.onCommand = onCommand
        self.onMode = onMode
        self.onModels = onModels
        self.onRestart = onRestart
        self.onQuit = onQuit
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if let dashboard {
                VStack(alignment: .leading, spacing: 6) {
                    InfoRow(label: "Mode", value: dashboard.modeText)
                    InfoRow(label: "Modèle", value: dashboard.modelText)
                    InfoRow(label: "File", value: dashboard.queueValue)
                    InfoRow(label: "Débit", value: dashboard.tpsText)
                    InfoRow(label: "RAM", value: dashboard.memoryValue)
                    EndpointRow(text: dashboard.endpointText, endpoint: dashboard.state?.endpoint ?? "")
                    if let error = dashboard.errorText {
                        Text(error)
                            .font(.caption)
                            .foregroundStyle(.red)
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                CommandRow(
                    available: Commands.available(for: dashboard.state),
                    busy: busy,
                    onCommand: onCommand
                )
                if let commandError {
                    Text(commandError)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                ModeSelector(state: dashboard.state, busy: busy, onMode: onMode)
                Divider()
                Text("Activité")
                    .font(.subheadline.bold())
                ActivityList(events: events)
            } else {
                EngineStatusView(state: engine, onRestart: onRestart)
            }
            Divider()
            ModelsRow(action: onModels)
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
                Image(systemName: "circle.fill")
                    .font(.caption)
                    .foregroundStyle(status.tint)
                Text(status.text)
                    .font(.caption)
            }
        }
    }

    /// Pastille et libellé : ceux du tableau de bord quand il est présent, sinon ceux du processus.
    private var status: (text: String, tint: Color) {
        if let dashboard {
            return (dashboard.statusText, dashboard.health.tint)
        }
        return (engine.label, engine.tint)
    }
}

/// Ligne « Modèles… » : ouvre la fenêtre des modèles.
struct ModelsRow: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: "square.stack.3d.up")
                    .frame(width: 16)
                Text("Modèles…")
                Spacer()
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}
