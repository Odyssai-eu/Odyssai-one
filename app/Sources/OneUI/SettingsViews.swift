import AppKit
import OneKit
import SwiftUI

/// Valeurs affichées par la section « Réglages ». Aucune référence à un objet observable.
public struct SettingsPanel: Sendable, Equatable {
    public var launchAtLogin: LoginItemStatus
    public var autoload: Bool
    public var published: Bool
    /// Dossier des modèles ; nil tant que le moteur ne l'a pas rendu.
    public var modelsDir: String?
    /// Clé d'API en clair, nil quand il n'y en a pas.
    public var apiKey: String?
    public var needsRestart: Bool
    public var lastError: String?
    /// Le serveur ne répond pas à la dernière lecture.
    public var isUnreachable: Bool

    public init(
        launchAtLogin: LoginItemStatus = .disabled,
        autoload: Bool = true,
        published: Bool = false,
        modelsDir: String? = nil,
        apiKey: String? = nil,
        needsRestart: Bool = false,
        lastError: String? = nil,
        isUnreachable: Bool = false
    ) {
        self.launchAtLogin = launchAtLogin
        self.autoload = autoload
        self.published = published
        self.modelsDir = modelsDir
        self.apiKey = apiKey
        self.needsRestart = needsRestart
        self.lastError = lastError
        self.isUnreachable = isUnreachable
    }
}

/// Textes de la section Réglages et de la confirmation de renouvellement, partagés par la section et la vue autonome.
enum SettingsCopy {
    static let renewTitle = "Renouveler la clé d'API ?"
    static let renewMessage = "Les applications qui utilisent l'ancienne clé cesseront de fonctionner."
    static let renew = "Renouveler"
    static let cancel = "Annuler"
    static let publishHelp = "Les autres appareils du réseau pourront utiliser ce Mac avec la clé d'API."
}

/// Contenu de la confirmation de renouvellement de la clé, tel qu'une alerte native la présente.
public struct RenewKeyConfirmView: View {
    public let onCancel: () -> Void
    public let onRenew: () -> Void

    public init(onCancel: @escaping () -> Void, onRenew: @escaping () -> Void) {
        self.onCancel = onCancel
        self.onRenew = onRenew
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: "key.fill")
                    .font(.system(size: 30))
                    .foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 6) {
                    Text(SettingsCopy.renewTitle)
                        .font(.headline)
                    Text(SettingsCopy.renewMessage)
                        .font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack {
                Spacer()
                Button(SettingsCopy.cancel, action: onCancel)
                    .keyboardShortcut(.defaultAction)
                Button(SettingsCopy.renew, role: .destructive, action: onRenew)
            }
        }
        .padding(16)
        .frame(width: 330, alignment: .leading)
    }
}

/// Section « Réglages » du menu, repliable. Chaque interrupteur reflète la valeur reçue, jamais un état local.
struct SettingsSection: View {
    let panel: SettingsPanel
    /// Affiche le bandeau de redémarrage ici (faux quand la grappe l'affiche déjà).
    let showRestart: Bool
    let onLaunchAtLogin: (Bool) -> Void
    let onAutoload: (Bool) -> Void
    let onChooseModelsDir: () -> Void
    let onPublish: (Bool) -> Void
    let onRenewKey: () -> Void
    let onCreateKey: () -> Void
    let onRestart: () -> Void
    let licensesAvailable: Bool
    let onOpenLicenses: () -> Void
    let onOpenSource: () -> Void

    @State private var expanded: Bool
    @State private var revealed: Bool
    @State private var confirmRenew = false
    @State private var copied = false

    init(panel: SettingsPanel, showRestart: Bool, expanded: Bool, revealed: Bool,
         onLaunchAtLogin: @escaping (Bool) -> Void, onAutoload: @escaping (Bool) -> Void,
         onChooseModelsDir: @escaping () -> Void,
         onPublish: @escaping (Bool) -> Void, onRenewKey: @escaping () -> Void,
         onCreateKey: @escaping () -> Void, onRestart: @escaping () -> Void,
         licensesAvailable: Bool, onOpenLicenses: @escaping () -> Void,
         onOpenSource: @escaping () -> Void) {
        self.panel = panel
        self.showRestart = showRestart
        self.onLaunchAtLogin = onLaunchAtLogin
        self.onAutoload = onAutoload
        self.onChooseModelsDir = onChooseModelsDir
        self.onPublish = onPublish
        self.onRenewKey = onRenewKey
        self.onCreateKey = onCreateKey
        self.onRestart = onRestart
        self.licensesAvailable = licensesAvailable
        self.onOpenLicenses = onOpenLicenses
        self.onOpenSource = onOpenSource
        _expanded = State(initialValue: expanded)
        _revealed = State(initialValue: revealed)
    }

    var body: some View {
        DisclosureGroup(isExpanded: $expanded) {
            VStack(alignment: .leading, spacing: 8) {
                if showRestart {
                    RestartBanner(action: onRestart)
                }
                launchRow
                SettingToggle(title: "Recharger le dernier modèle", isOn: panel.autoload, onChange: onAutoload)
                modelsDirRow
                SettingToggle(title: "Publier sur le réseau local", isOn: panel.published, onChange: onPublish)
                Text(SettingsCopy.publishHelp)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                keyRows
                if let error = panel.lastError {
                    Text(error)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                if panel.isUnreachable {
                    Text("Moteur injoignable")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
                LegalRow(
                    licensesAvailable: licensesAvailable,
                    onOpenLicenses: onOpenLicenses,
                    onOpenSource: onOpenSource
                )
                .padding(.top, 4)
            }
            .padding(.top, 6)
            .confirmationDialog(SettingsCopy.renewTitle, isPresented: $confirmRenew, titleVisibility: .visible) {
                Button(SettingsCopy.renew, role: .destructive, action: onRenewKey)
                Button(SettingsCopy.cancel, role: .cancel) {}
            } message: {
                Text(SettingsCopy.renewMessage)
            }
        } label: {
            Text("Réglages")
                .font(.subheadline.bold())
        }
    }

    private var launchRow: some View {
        VStack(alignment: .leading, spacing: 2) {
            SettingToggle(
                title: "Lancer au démarrage du Mac",
                isOn: panel.launchAtLogin == .enabled,
                enabled: panel.launchAtLogin != .unavailable,
                onChange: onLaunchAtLogin
            )
            if let help = SettingsFormat.loginText(panel.launchAtLogin) {
                Text(help)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    /// Libellé, puis chemin tronqué au milieu et « Choisir… » sur la ligne suivante.
    private var modelsDirRow: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text("Dossier des modèles")
                .font(.callout)
            HStack(spacing: 8) {
                Text(panel.modelsDir ?? "Non défini")
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .help(panel.modelsDir ?? "")
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button("Choisir…", action: onChooseModelsDir)
                    .controlSize(.small)
            }
        }
    }

    /// Clé masquée, œil, copie ; « Renouveler » ou « Créer une clé » sur une seconde ligne.
    private var keyRows: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .center, spacing: 8) {
                Text("Clé d'API")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(width: 64, alignment: .leading)
                if let key = panel.apiKey {
                    Text(revealed ? key : SettingsFormat.maskedKey(key))
                        .font(.caption.monospaced())
                        .lineLimit(1)
                        .truncationMode(.middle)
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                    Button {
                        revealed.toggle()
                    } label: {
                        Image(systemName: revealed ? "eye.slash" : "eye")
                    }
                    .buttonStyle(.borderless)
                    .fixedSize()
                    .help(revealed ? "Masquer la clé" : "Afficher la clé")
                    Button {
                        copy(key)
                    } label: {
                        Image(systemName: copied ? "checkmark" : "doc.on.doc")
                    }
                    .buttonStyle(.borderless)
                    .fixedSize()
                    .help("Copier la clé")
                    .task(id: copied) {
                        guard copied else {
                            return
                        }
                        try? await Task.sleep(for: .seconds(1.5))
                        copied = false
                    }
                } else {
                    Text("Aucune clé")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            HStack {
                Spacer()
                if panel.apiKey == nil {
                    Button("Créer une clé", action: onCreateKey)
                        .controlSize(.small)
                } else {
                    Button("Renouveler") {
                        confirmRenew = true
                    }
                    .controlSize(.small)
                }
            }
        }
    }

    private func copy(_ key: String) {
        let pasteboard = NSPasteboard.general
        pasteboard.clearContents()
        pasteboard.setString(key, forType: .string)
        copied = true
    }
}

/// Tout en bas de « Réglages » : liens vers les licences tierces et le code source (AGPL v3).
/// « Licences » est désactivé tant que le fichier THIRD-PARTY-LICENSES.txt n'est pas dans l'app.
struct LegalRow: View {
    let licensesAvailable: Bool
    let onOpenLicenses: () -> Void
    let onOpenSource: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text("Licences et sources")
                    .font(.callout)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button("Licences", action: onOpenLicenses)
                    .buttonStyle(.link)
                    .disabled(!licensesAvailable)
                    .help(licensesAvailable ? "Ouvrir les licences des composants tiers" : "Disponible dans l'app installée")
                Button("Code source", action: onOpenSource)
                    .buttonStyle(.link)
                    .help("Ouvrir le dépôt d'Odyssai-one")
            }
            .controlSize(.small)
            Text("Licence AGPL v3")
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// Une ligne « libellé — interrupteur natif », interrupteur aligné à droite. Reflète `isOn`.
struct SettingToggle: View {
    let title: String
    let isOn: Bool
    var enabled = true
    let onChange: (Bool) -> Void

    var body: some View {
        HStack(spacing: 8) {
            Text(title)
                .font(.callout)
                .foregroundStyle(enabled ? Color.primary : Color.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
            Toggle(title, isOn: Binding(get: { isOn }, set: { onChange($0) }))
                .toggleStyle(.switch)
                .controlSize(.small)
                .labelsHidden()
                .disabled(!enabled)
        }
    }
}
