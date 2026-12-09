import OneKit
import SwiftUI

/// Menu de la barre des menus : l'essentiel (nom, état, modèle, débit, endpoint), le texte d'erreur,
/// le bouton du tableau de bord et Quitter. Tout le reste vit dans la fenêtre « Tableau de bord ».
/// La vue ne lit aucun objet observable : les données arrivent par paramètres, les actions repartent par fermetures.
public struct MenuView: View {
    /// Processus du serveur (démarrage, marche, panne…).
    public var engine: EngineState
    /// Tableau de bord, présent quand le serveur tourne (même si injoignable : `state` est alors nil).
    public var dashboard: Dashboard?
    public var version: String
    /// Ouvre la fenêtre « Tableau de bord ».
    public var onOpenDashboard: () -> Void
    /// Relance le serveur (bouton de la panne).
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
                // Une colonne de libellés pour toutes les lignes : plus large quand une ligne d'activité est là.
                let labelWidth: CGFloat = dashboard.isRunning ? 96 : 64
                VStack(alignment: .leading, spacing: 6) {
                    InfoRow(label: Copy.model, value: dashboard.modelText, labelWidth: labelWidth)
                    if let draft = dashboard.draftText {
                        InfoRow(label: Copy.drafter, value: draft, labelWidth: labelWidth)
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

    /// Pastille et libellé : ceux du tableau de bord quand il est présent, sinon ceux du processus.
    /// Pendant une requête, le libellé compte les requêtes en cours.
    private var status: (text: String, tint: Color) {
        if let dashboard {
            let text = dashboard.isRunning ? dashboard.runningTitle : dashboard.statusText
            return (text, dashboard.health.tint)
        }
        return (engine.label, engine.tint)
    }
}
