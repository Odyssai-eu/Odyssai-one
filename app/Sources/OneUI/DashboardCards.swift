import OneKit
import AppKit
import SwiftUI

/// Carte à fond de contrôle, bordure fine, sans ombre : le support de chaque section du tableau de bord.
struct Card<Content: View>: View {
    let content: Content

    init(@ViewBuilder content: () -> Content) {
        self.content = content()
    }

    var body: some View {
        content
            .padding(16)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(
                RoundedRectangle(cornerRadius: 10)
                    .fill(Color(nsColor: .controlBackgroundColor))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 10)
                    .stroke(Color(nsColor: .separatorColor), lineWidth: 1)
            )
    }
}

/// Tuile de métrique : libellé en majuscules, valeur en grand. Le bouton de copie optionnel se met sur la ligne
/// du libellé, pour que la valeur garde toute la largeur de la tuile.
struct MetricTile: View {
    let label: String
    let value: String
    var monospaced = false
    /// Texte copié par le bouton ; nil : pas de bouton.
    var copyValue: String?
    var copyHelp = Copy.copyValue

    var body: some View {
        Card {
            VStack(alignment: .leading, spacing: 6) {
                HStack(alignment: .center, spacing: 6) {
                    Text(label.uppercased())
                        .font(.caption)
                        .foregroundStyle(.secondary)
                    Spacer(minLength: 0)
                    if let copyValue {
                        CopyButton(value: copyValue, help: copyHelp)
                    }
                }
                Text(value)
                    .font(monospaced ? .callout.monospaced() : .title2)
                    .monospacedDigit()
                    // Un endpoint passe sur deux lignes avant d'être tronqué : une URL coupée au milieu se lit mal.
                    .lineLimit(monospaced ? 2 : 1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .help(value)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

/// Carte « Activité » de la vue d'ensemble : requêtes en cours et en file, préremplissage, génération, et sur un
/// master le nombre de requêtes dans la grappe. Au repos elle n'affiche que « En cours » à zéro.
struct LiveActivityCard: View {
    let dashboard: Dashboard

    var body: some View {
        Card {
            VStack(alignment: .leading, spacing: 8) {
                Text(Copy.activity)
                    .font(.subheadline.bold())
                InfoRow(label: Copy.liveRunning, value: String(dashboard.activity.active), labelWidth: 120)
                if let waiting = dashboard.waitingText {
                    InfoRow(label: Copy.liveWaiting, value: waiting, labelWidth: 120)
                }
                if let prefill = dashboard.prefillText {
                    InfoRow(label: Copy.livePrefill, value: prefill, labelWidth: 120)
                }
                if let generation = dashboard.generationText {
                    InfoRow(label: Copy.liveGeneration, value: generation, labelWidth: 120)
                }
                if let cluster = dashboard.clusterRequestsText {
                    Text(cluster)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
        }
    }
}

/// Carte « Embeddings » de la vue d'ensemble : nom, état, erreur, requêtes en cours, et le bouton de déchargement.
/// Affichée seulement quand le serveur rend un modèle d'embeddings.
struct EmbeddingsCard: View {
    let dashboard: Dashboard
    let busy: Bool
    let onUnload: () -> Void

    var body: some View {
        Card {
            VStack(alignment: .leading, spacing: 8) {
                HStack(alignment: .center, spacing: 8) {
                    Text(Copy.embeddings)
                        .font(.subheadline.bold())
                    Spacer(minLength: 0)
                    Button(Copy.commandUnload, action: onUnload)
                        .buttonStyle(.bordered)
                        .controlSize(.small)
                        .disabled(busy || !dashboard.canUnloadEmbeddings)
                }
                InfoRow(label: Copy.model, value: dashboard.embeddingsName, labelWidth: 120)
                InfoRow(label: Copy.state, value: dashboard.embeddingsStateText, labelWidth: 120)
                InfoRow(label: Copy.liveRunning, value: dashboard.embeddingsRunningText, labelWidth: 120)
                if let error = dashboard.embeddingsErrorText {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }
}

/// Tuiles égales : quatre sur une rangée à partir de 700 points de large, deux par ligne en dessous.
struct TileGrid: Layout {
    /// Largeur à partir de laquelle les quatre tuiles tiennent sur une rangée.
    static let fourColumnsWidth: CGFloat = 700
    static let spacing: CGFloat = 16

    func sizeThatFits(proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) -> CGSize {
        let width = proposal.width ?? 0
        let rows = Self.rows(width: width, subviews: subviews)
        return CGSize(width: width, height: rows.height)
    }

    func placeSubviews(in bounds: CGRect, proposal: ProposedViewSize, subviews: Subviews, cache: inout ()) {
        let rows = Self.rows(width: bounds.width, subviews: subviews)
        for (index, subview) in subviews.enumerated() {
            let row = index / rows.columns
            let column = index % rows.columns
            let origin = CGPoint(
                x: bounds.minX + CGFloat(column) * (rows.tileWidth + Self.spacing),
                y: bounds.minY + rows.tops[row]
            )
            subview.place(
                at: origin,
                anchor: .topLeading,
                proposal: ProposedViewSize(width: rows.tileWidth, height: rows.heights[row])
            )
        }
    }

    private struct Rows {
        let columns: Int
        let tileWidth: CGFloat
        /// Position verticale du haut de chaque rangée.
        let tops: [CGFloat]
        /// Hauteur de chaque rangée : la plus haute de ses tuiles.
        let heights: [CGFloat]
        let height: CGFloat
    }

    private static func rows(width: CGFloat, subviews: Subviews) -> Rows {
        let columns = width >= fourColumnsWidth ? 4 : 2
        let tileWidth = max(0, (width - spacing * CGFloat(columns - 1)) / CGFloat(columns))
        var tops: [CGFloat] = []
        var heights: [CGFloat] = []
        var top: CGFloat = 0
        for start in stride(from: 0, to: subviews.count, by: columns) {
            let end = min(start + columns, subviews.count)
            let height = subviews[start..<end]
                .map { $0.sizeThatFits(ProposedViewSize(width: tileWidth, height: nil)).height }
                .max() ?? 0
            tops.append(top)
            heights.append(height)
            top += height + spacing
        }
        let total = heights.isEmpty ? 0 : top - spacing
        return Rows(columns: columns, tileWidth: tileWidth, tops: tops, heights: heights, height: total)
    }
}
