import OneKit
import AppKit
import SwiftUI

/// Card with a control background, thin border, no shadow: the container for each dashboard section.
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

/// Metric tile: uppercase label, large value. The optional copy button sits on the label
/// line, so the value keeps the full width of the tile.
struct MetricTile: View {
    let label: String
    let value: String
    var monospaced = false
    /// Text copied by the button; nil: no button.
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
                    // An endpoint wraps onto two lines before being truncated: a URL cut in the middle reads badly.
                    .lineLimit(monospaced ? 2 : 1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .help(value)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

/// "Activity" card of the overview: running and queued requests, prefill, generation, and on a
/// master the number of requests in the cluster. At rest it only shows "Running" at zero.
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

/// "Embeddings" card of the overview: name, state, error, running requests, and the unload button.
/// Shown only when the server serves an embeddings model.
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

/// Equal tiles: four per row from 700 points wide, two per line below that.
struct TileGrid: Layout {
    /// Width from which the four tiles fit on one row.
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
        /// Vertical position of the top of each row.
        let tops: [CGFloat]
        /// Height of each row: the tallest of its tiles.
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
