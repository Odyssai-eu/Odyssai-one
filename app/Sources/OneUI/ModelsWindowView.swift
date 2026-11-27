import OneKit
import SwiftUI

/// Fenêtre Modèles. Alimentée par des valeurs et des fermetures : aucun objet observable dedans.
public struct ModelsWindowView: View {
    public var rows: [ModelRow]
    public var search: String
    public var catalogStale: Bool
    public var catalogError: String?
    public var fetchedAt: Date?
    public var isUnreachable: Bool
    public var prompt: Prompt?
    public var onSearch: @MainActor @Sendable (String) -> Void
    public var onRefreshCatalog: () -> Void
    public var onLoad: (String) -> Void
    public var onDownload: (String) -> Void
    public var onCancelDownload: (String) -> Void
    public var onConfirmPrompt: () -> Void
    public var onDismissPrompt: () -> Void

    public init(
        rows: [ModelRow],
        search: String,
        catalogStale: Bool,
        catalogError: String?,
        fetchedAt: Date?,
        isUnreachable: Bool,
        prompt: Prompt?,
        onSearch: @escaping @MainActor @Sendable (String) -> Void,
        onRefreshCatalog: @escaping () -> Void,
        onLoad: @escaping (String) -> Void,
        onDownload: @escaping (String) -> Void,
        onCancelDownload: @escaping (String) -> Void,
        onConfirmPrompt: @escaping () -> Void,
        onDismissPrompt: @escaping () -> Void
    ) {
        self.rows = rows
        self.search = search
        self.catalogStale = catalogStale
        self.catalogError = catalogError
        self.fetchedAt = fetchedAt
        self.isUnreachable = isUnreachable
        self.prompt = prompt
        self.onSearch = onSearch
        self.onRefreshCatalog = onRefreshCatalog
        self.onLoad = onLoad
        self.onDownload = onDownload
        self.onCancelDownload = onCancelDownload
        self.onConfirmPrompt = onConfirmPrompt
        self.onDismissPrompt = onDismissPrompt
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack(spacing: 8) {
                TextField("Rechercher un modèle", text: Binding(get: { search }, set: { value in onSearch(value) }))
                    .textFieldStyle(.roundedBorder)
                Button(action: onRefreshCatalog) {
                    Image(systemName: "arrow.clockwise")
                }
                .buttonStyle(.bordered)
                .help("Rafraîchir le catalogue")
                .accessibilityLabel("Rafraîchir le catalogue")
                .disabled(isUnreachable)
            }
            catalogLine
            if isUnreachable, !rows.isEmpty {
                Text("Moteur injoignable")
                    .font(.caption)
                    .foregroundStyle(.red)
            }
            content
        }
        .padding(14)
        .frame(minWidth: 480, idealWidth: 560, maxWidth: .infinity,
               minHeight: 360, idealHeight: 480, maxHeight: .infinity, alignment: .top)
        .sheet(isPresented: sheetBinding) {
            if let prompt {
                ModelPromptView(prompt: prompt, onCancel: onDismissPrompt, onConfirm: onConfirmPrompt)
            }
        }
        .alert("Modèles", isPresented: alertBinding) {
            Button("OK", action: onDismissPrompt)
        } message: {
            Text(errorMessage ?? "")
        }
    }

    @ViewBuilder
    private var catalogLine: some View {
        if catalogStale {
            Label("Catalogue non mis à jour — \(catalogError ?? "pas de réponse")", systemImage: "exclamationmark.triangle")
                .font(.caption)
                .foregroundStyle(.orange)
                .lineLimit(2)
        } else if let fetchedAt {
            Text("Catalogue du \(fetchedAt.formatted(date: .numeric, time: .omitted))")
                .font(.caption)
                .foregroundStyle(.secondary)
        }
    }

    @ViewBuilder
    private var content: some View {
        if rows.isEmpty {
            VStack {
                Spacer()
                Text(emptyText)
                    .foregroundStyle(.secondary)
                Spacer()
            }
            .frame(maxWidth: .infinity)
        } else {
            List(rows) { row in
                ModelRowView(
                    row: row,
                    onLoad: onLoad,
                    onDownload: onDownload,
                    onCancelDownload: onCancelDownload
                )
            }
            .listStyle(.inset)
        }
    }

    private var emptyText: String {
        if isUnreachable {
            return "Moteur injoignable"
        }
        return search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            ? "Aucun modèle pour ce mode"
            : "Aucun résultat"
    }

    private var sheetBinding: Binding<Bool> {
        Binding(
            get: { isSheet },
            set: { shown in
                if !shown {
                    onDismissPrompt()
                }
            }
        )
    }

    private var alertBinding: Binding<Bool> {
        Binding(
            get: { errorMessage != nil },
            set: { shown in
                if !shown {
                    onDismissPrompt()
                }
            }
        )
    }

    private var isSheet: Bool {
        switch prompt {
        case .approveCode, .tooLarge: true
        case .error, nil: false
        }
    }

    private var errorMessage: String? {
        if case .error(let message) = prompt {
            return message
        }
        return nil
    }
}

/// Une ligne : nom et détail à gauche, action selon le statut à droite.
private struct ModelRowView: View {
    let row: ModelRow
    let onLoad: (String) -> Void
    let onDownload: (String) -> Void
    let onCancelDownload: (String) -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(row.name)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .help(row.id)
                Text(detailLine)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if row.needsCodeApproval {
                Image(systemName: "exclamationmark.shield")
                    .foregroundStyle(.orange)
                    .help("Contient du code non approuvé")
                    .accessibilityLabel("Contient du code non approuvé")
            }
            status
                .frame(width: 210, alignment: .trailing)
        }
        .opacity(isTooLarge ? 0.5 : 1)
        .padding(.vertical, 2)
    }

    private var detailLine: String {
        [row.detailText, row.sizeText]
            .filter { !$0.isEmpty }
            .joined(separator: " · ")
    }

    private var isTooLarge: Bool {
        if case .tooLarge = row.status {
            return true
        }
        return false
    }

    @ViewBuilder
    private var status: some View {
        switch row.status {
        case .loaded:
            Label("Chargé", systemImage: "checkmark.circle.fill")
                .font(.caption)
                .foregroundStyle(.green)
        case .installed:
            Button("Charger") { onLoad(row.id) }
                .buttonStyle(.bordered)
                .controlSize(.small)
        case .downloadable:
            Button("Télécharger") { onDownload(row.id) }
                .buttonStyle(.bordered)
                .controlSize(.small)
        case .tooLarge(let requiredGB):
            Text("Demande \(ModelList.gigabytesText(requiredGB)) de RAM")
                .font(.caption)
                .foregroundStyle(.secondary)
        case .downloading(let fraction, let stateText):
            HStack(spacing: 8) {
                VStack(alignment: .trailing, spacing: 2) {
                    ProgressView(value: fraction)
                        .progressViewStyle(.linear)
                        .frame(width: 100)
                    Text(stateText)
                        .font(.caption2)
                        .foregroundStyle(.secondary)
                }
                Button("Annuler") { onCancelDownload(row.id) }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        case .failed(let message):
            VStack(alignment: .trailing, spacing: 2) {
                Text(message)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .lineLimit(2)
                    .multilineTextAlignment(.trailing)
                Button("Réessayer") { onDownload(row.id) }
                    .buttonStyle(.bordered)
                    .controlSize(.small)
            }
        }
    }
}

/// Contenu de la feuille de confirmation (code non approuvé, modèle trop gros) ; utilisable seul.
public struct ModelPromptView: View {
    public let prompt: Prompt
    public let onCancel: () -> Void
    public let onConfirm: () -> Void

    public init(prompt: Prompt, onCancel: @escaping () -> Void, onConfirm: @escaping () -> Void) {
        self.prompt = prompt
        self.onCancel = onCancel
        self.onConfirm = onConfirm
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            switch prompt {
            case .approveCode(let modelID, let files):
                Text("Ce modèle contient du code")
                    .font(.headline)
                Text("Charger ce modèle exécute du code Python fourni avec lui. Fichiers :")
                    .fixedSize(horizontal: false, vertical: true)
                ScrollView(.vertical) {
                    VStack(alignment: .leading, spacing: 3) {
                        ForEach(Array(files.enumerated()), id: \.offset) { _, file in
                            Text(file)
                                .font(.caption.monospaced())
                                .textSelection(.enabled)
                        }
                    }
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(8)
                }
                .frame(maxHeight: 160)
                .background(RoundedRectangle(cornerRadius: 6).fill(Color.primary.opacity(0.06)))
                Text(modelID)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                buttons
            case .tooLarge(let modelID, let sizeText, let ramText):
                Text("Modèle trop gros pour ce Mac : \(unbroken(sizeText)) pour \(unbroken(ramText)) de RAM")
                    .font(.headline)
                    .fixedSize(horizontal: false, vertical: true)
                Text(modelID)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                buttons
            case .error(let message):
                Text(message)
                    .fixedSize(horizontal: false, vertical: true)
                HStack {
                    Spacer()
                    Button("OK", action: onCancel)
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(20)
        .frame(width: 380, alignment: .leading)
    }

    /// Une espace insécable avant l'unité : « 32,0 Go » ne se coupe jamais entre le nombre et « Go ».
    private func unbroken(_ size: String) -> String {
        size.replacingOccurrences(of: " Go", with: "\u{00A0}Go").replacingOccurrences(of: " Mo", with: "\u{00A0}Mo")
    }

    private var buttons: some View {
        HStack {
            Spacer()
            Button("Annuler", action: onCancel)
                .keyboardShortcut(.defaultAction)
            Button("Charger quand même", role: .destructive, action: onConfirm)
        }
    }
}
