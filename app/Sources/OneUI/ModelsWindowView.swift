import OneKit
import SwiftUI

/// Fenêtre Modèles. Alimentée par des valeurs et des fermetures : aucun objet observable dedans.
public struct ModelsWindowView: View {
    public var rows: [ModelRow]
    public var search: String
    /// Dossier des modèles ; nil tant que le moteur ne l'a pas rendu.
    public var modelsDir: String?
    public var isUnreachable: Bool
    public var prompt: Prompt?
    public var onSearch: @MainActor @Sendable (String) -> Void
    public var onOpenFolder: () -> Void
    public var onLoad: (String) -> Void
    public var onConfirmPrompt: () -> Void
    public var onDismissPrompt: () -> Void

    public init(
        rows: [ModelRow],
        search: String,
        modelsDir: String?,
        isUnreachable: Bool,
        prompt: Prompt?,
        onSearch: @escaping @MainActor @Sendable (String) -> Void,
        onOpenFolder: @escaping () -> Void,
        onLoad: @escaping (String) -> Void,
        onConfirmPrompt: @escaping () -> Void,
        onDismissPrompt: @escaping () -> Void
    ) {
        self.rows = rows
        self.search = search
        self.modelsDir = modelsDir
        self.isUnreachable = isUnreachable
        self.prompt = prompt
        self.onSearch = onSearch
        self.onOpenFolder = onOpenFolder
        self.onLoad = onLoad
        self.onConfirmPrompt = onConfirmPrompt
        self.onDismissPrompt = onDismissPrompt
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            TextField("Rechercher un modèle", text: Binding(get: { search }, set: { value in onSearch(value) }))
                .textFieldStyle(.roundedBorder)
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

    /// Liste, ou état vide avec le dossier ; le pied de page ne s'affiche qu'avec la liste.
    @ViewBuilder
    private var content: some View {
        if rows.isEmpty {
            VStack(spacing: 12) {
                Spacer()
                Text(emptyText)
                    .foregroundStyle(.secondary)
                if !isSearching {
                    FolderLine(path: modelsDir, onOpenFolder: onOpenFolder)
                }
                Spacer()
            }
            .frame(maxWidth: .infinity)
        } else {
            List(rows) { row in
                ModelRowView(row: row, onLoad: onLoad)
            }
            .listStyle(.inset)
            FolderLine(path: modelsDir, onOpenFolder: onOpenFolder)
        }
    }

    private var isSearching: Bool {
        !search.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    private var emptyText: String {
        if isUnreachable {
            return "Moteur injoignable"
        }
        return isSearching ? "Aucun résultat" : "Aucun modèle dans ce dossier."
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

/// Chemin du dossier des modèles, tronqué au milieu, et le bouton « Ouvrir le dossier ».
struct FolderLine: View {
    let path: String?
    let onOpenFolder: () -> Void

    var body: some View {
        HStack(spacing: 8) {
            Text(path ?? "Dossier inconnu")
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .help(path ?? "")
                .frame(maxWidth: .infinity, alignment: .leading)
            Button("Ouvrir le dossier", action: onOpenFolder)
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(path == nil)
        }
    }
}

/// Une ligne : nom à gauche, action selon le statut à droite.
private struct ModelRowView: View {
    let row: ModelRow
    let onLoad: (String) -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                Text(row.id)
                    .lineLimit(1)
                    .truncationMode(.middle)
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
                .frame(width: 120, alignment: .trailing)
        }
        .padding(.vertical, 2)
    }

    private var detailLine: String {
        [row.detailText, row.sizeText]
            .filter { !$0.isEmpty }
            .joined(separator: " · ")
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
