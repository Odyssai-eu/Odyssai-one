import OneKit
import SwiftUI

/// Valeurs affichées par la section « Réglages ». Aucune référence à un objet observable.
public struct SettingsPanel: Sendable, Equatable {
    public var launchAtLogin: LoginItemStatus
    public var autoload: Bool
    /// Lot continu ; faux tant que le moteur ne l'a pas rendu.
    public var batch: Bool
    /// Vrai quand un modèle est chargé : le lot ne peut pas changer.
    public var batchLocked: Bool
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
        batch: Bool = false,
        batchLocked: Bool = false,
        published: Bool = false,
        modelsDir: String? = nil,
        apiKey: String? = nil,
        needsRestart: Bool = false,
        lastError: String? = nil,
        isUnreachable: Bool = false
    ) {
        self.launchAtLogin = launchAtLogin
        self.autoload = autoload
        self.batch = batch
        self.batchLocked = batchLocked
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
    static let publishHelp = "Les autres appareils du réseau pourront utiliser ce Mac."
    static let clearTitle = "Effacer la clé d'API ?"
    static let clearMessage = "Les applications qui utilisent cette clé cesseront de fonctionner."
    static let clear = "Effacer"
    static let none = "Aucune"
    static let paste = "Coller…"
    static let save = "Enregistrer"
    static let generate = "Générer"
    static let publishedWithoutKey = "Publié sans clé : toute machine du réseau local peut utiliser l'API."
    static let batchHelp = "Sert plusieurs requêtes à la fois. Le drafter est ignoré : une requête seule est plus lente."
    static let batchLocked = "Déchargez le modèle pour changer ce réglage."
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

/// Section « Réglages » du tableau de bord, toujours visible. Chaque interrupteur reflète la valeur reçue, jamais un état local.
struct SettingsSection: View {
    let panel: SettingsPanel
    /// Affiche le bandeau de redémarrage ici (faux quand la grappe l'affiche déjà).
    let showRestart: Bool
    let onLaunchAtLogin: (Bool) -> Void
    let onAutoload: (Bool) -> Void
    let onBatch: (Bool) -> Void
    let onChooseModelsDir: () -> Void
    let onPublish: (Bool) -> Void
    /// « Générer » : tire une nouvelle clé (confirmée ici si une clé existe déjà).
    let onRenewKey: () -> Void
    /// « Coller… » puis « Enregistrer » : la clé saisie, rognée par l'appelant.
    let onPasteKey: (String) -> Void
    /// « Aucune » après confirmation : efface la clé.
    let onClearKey: () -> Void
    let onRestart: () -> Void
    let licensesAvailable: Bool
    let onOpenLicenses: () -> Void
    let onOpenSource: () -> Void

    @State private var revealed: Bool
    @State private var pasting: Bool
    @State private var pastedKey = ""
    @State private var confirmRenew = false
    @State private var confirmClear = false

    init(panel: SettingsPanel, showRestart: Bool, revealed: Bool, pasteOpened: Bool = false,
         onLaunchAtLogin: @escaping (Bool) -> Void, onAutoload: @escaping (Bool) -> Void,
         onBatch: @escaping (Bool) -> Void,
         onChooseModelsDir: @escaping () -> Void,
         onPublish: @escaping (Bool) -> Void, onRenewKey: @escaping () -> Void,
         onPasteKey: @escaping (String) -> Void, onClearKey: @escaping () -> Void,
         onRestart: @escaping () -> Void,
         licensesAvailable: Bool, onOpenLicenses: @escaping () -> Void,
         onOpenSource: @escaping () -> Void) {
        self.panel = panel
        self.showRestart = showRestart
        self.onLaunchAtLogin = onLaunchAtLogin
        self.onAutoload = onAutoload
        self.onBatch = onBatch
        self.onChooseModelsDir = onChooseModelsDir
        self.onPublish = onPublish
        self.onRenewKey = onRenewKey
        self.onPasteKey = onPasteKey
        self.onClearKey = onClearKey
        self.onRestart = onRestart
        self.licensesAvailable = licensesAvailable
        self.onOpenLicenses = onOpenLicenses
        self.onOpenSource = onOpenSource
        _revealed = State(initialValue: revealed)
        _pasting = State(initialValue: pasteOpened)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if showRestart {
                RestartBanner(action: onRestart)
            }
            launchRow
            SettingToggle(title: "Recharger le dernier modèle", isOn: panel.autoload, onChange: onAutoload)
            SettingToggle(
                title: "Lot continu",
                isOn: panel.batch,
                enabled: !panel.batchLocked,
                onChange: onBatch
            )
            Text(panel.batchLocked ? SettingsCopy.batchLocked : SettingsCopy.batchHelp)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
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
        .confirmationDialog(SettingsCopy.renewTitle, isPresented: $confirmRenew, titleVisibility: .visible) {
            Button(SettingsCopy.renew, role: .destructive, action: onRenewKey)
            Button(SettingsCopy.cancel, role: .cancel) {}
        } message: {
            Text(SettingsCopy.renewMessage)
        }
        .confirmationDialog(SettingsCopy.clearTitle, isPresented: $confirmClear, titleVisibility: .visible) {
            Button(SettingsCopy.clear, role: .destructive, action: onClearKey)
            Button(SettingsCopy.cancel, role: .cancel) {}
        } message: {
            Text(SettingsCopy.clearMessage)
        }
    }

    /// Envoie la clé collée (rognée) puis referme le champ. Un texte vide ne part pas.
    private func savePasted() {
        let key = pastedKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else {
            return
        }
        onPasteKey(key)
        pastedKey = ""
        pasting = false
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

    /// Clé masquée, œil, copie ; sur la seconde ligne : Aucune, Coller…, Générer. « Coller… » ouvre un champ
    /// sous la ligne. Publié sans clé : un avertissement.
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
                    CopyButton(value: key, help: "Copier la clé")
                } else {
                    Text("Aucune clé")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            HStack(spacing: 6) {
                Spacer()
                Button(SettingsCopy.none) {
                    confirmClear = true
                }
                .controlSize(.small)
                .disabled(panel.apiKey == nil)
                Button(SettingsCopy.paste) {
                    pasting.toggle()
                }
                .controlSize(.small)
                Button(SettingsCopy.generate) {
                    if panel.apiKey == nil {
                        onRenewKey()
                    } else {
                        confirmRenew = true
                    }
                }
                .controlSize(.small)
            }
            if pasting {
                HStack(spacing: 6) {
                    SecureField("Clé d'API", text: $pastedKey)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption.monospaced())
                        .onSubmit(savePasted)
                    Button(SettingsCopy.save, action: savePasted)
                        .controlSize(.small)
                        .disabled(pastedKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    Button(SettingsCopy.cancel) {
                        pastedKey = ""
                        pasting = false
                    }
                    .controlSize(.small)
                }
            }
            if panel.published && panel.apiKey == nil {
                Text(SettingsCopy.publishedWithoutKey)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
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
