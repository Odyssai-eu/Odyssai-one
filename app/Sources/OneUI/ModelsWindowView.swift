import OneKit
import SwiftUI

/// Content of the Models tab, which fills its area. Driven by values and closures: no observable object inside.
public struct ModelsWindowView: View {
    public var rows: [ModelRow]
    public var search: String
    /// Models folder; nil until the engine has returned it.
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
            TextField(Copy.searchModels, text: Binding(get: { search }, set: { value in onSearch(value) }))
                .textFieldStyle(.roundedBorder)
            if isUnreachable, !rows.isEmpty {
                Text(Copy.engineUnreachable)
                    .font(.caption)
                    .foregroundStyle(.red)
            }
            content
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .top)
        .sheet(isPresented: sheetBinding) {
            if let prompt {
                ModelPromptView(prompt: prompt, onCancel: onDismissPrompt, onConfirm: onConfirmPrompt)
            }
        }
        .alert(Copy.sectionModels, isPresented: alertBinding) {
            Button(Copy.ok, action: onDismissPrompt)
        } message: {
            Text(errorMessage ?? "")
        }
    }

    /// List, or empty state with the folder; the footer is only shown with the list.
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
            return Copy.engineUnreachable
        }
        return isSearching ? Copy.noResults : Copy.noModelInFolder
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

/// Path to the models folder, truncated in the middle, and the "Open Folder" button.
struct FolderLine: View {
    let path: String?
    let onOpenFolder: () -> Void

    var body: some View {
        HStack(spacing: 8) {
            Text(path ?? Copy.unknownFolder)
                .font(.caption.monospaced())
                .foregroundStyle(.secondary)
                .lineLimit(1)
                .truncationMode(.middle)
                .help(path ?? "")
                .frame(maxWidth: .infinity, alignment: .leading)
            Button(Copy.openFolder, action: onOpenFolder)
                .buttonStyle(.bordered)
                .controlSize(.small)
                .disabled(path == nil)
        }
    }
}

/// One row: name on the left, action according to status on the right.
private struct ModelRowView: View {
    let row: ModelRow
    let onLoad: (String) -> Void

    var body: some View {
        HStack(alignment: .center, spacing: 10) {
            VStack(alignment: .leading, spacing: 2) {
                HStack(spacing: 6) {
                    Text(row.id)
                        .lineLimit(1)
                        .truncationMode(.middle)
                    if row.isEmbeddings {
                        Text(Copy.embeddings)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                            .padding(.horizontal, 5)
                            .padding(.vertical, 1)
                            .background(Capsule().fill(Color.primary.opacity(0.08)))
                    }
                }
                Text(detailLine)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            if row.needsCodeApproval {
                Image(systemName: "exclamationmark.shield")
                    .foregroundStyle(.orange)
                    .help(Copy.untrustedCode)
                    .accessibilityLabel(Copy.untrustedCode)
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
            Label(Copy.loaded, systemImage: "checkmark.circle.fill")
                .font(.caption)
                .foregroundStyle(.green)
        case .installed:
            Button(Copy.load) { onLoad(row.id) }
                .buttonStyle(.bordered)
                .controlSize(.small)
        }
    }
}

/// Content of the confirmation sheet (unapproved code, model too large); usable on its own.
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
                Text(Copy.modelHasCode)
                    .font(.headline)
                Text(Copy.modelHasCodeDetail)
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
                Text(Copy.modelTooLarge(unbroken(sizeText), unbroken(ramText)))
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
                    Button(Copy.ok, action: onCancel)
                        .keyboardShortcut(.defaultAction)
                }
            }
        }
        .padding(20)
        .frame(width: 380, alignment: .leading)
    }

    /// A non-breaking space before the unit: "32.0 GB" never breaks between the number and "GB".
    private func unbroken(_ size: String) -> String {
        size.replacingOccurrences(of: " " + Copy.gigabyte, with: "\u{00A0}" + Copy.gigabyte)
            .replacingOccurrences(of: " " + Copy.megabyte, with: "\u{00A0}" + Copy.megabyte)
    }

    private var buttons: some View {
        HStack {
            Spacer()
            Button(Copy.cancel, action: onCancel)
                .keyboardShortcut(.defaultAction)
            Button(Copy.loadAnyway, role: .destructive, action: onConfirm)
        }
    }
}
