import OneKit
import SwiftUI

/// Values displayed by the "Settings" section. No reference to an observable object.
public struct SettingsPanel: Sendable, Equatable {
    public var launchAtLogin: LoginItemStatus
    public var autoload: Bool
    /// Continuous batching; false until the engine has returned it.
    public var batch: Bool
    /// True when a model is loaded: batching cannot change.
    public var batchLocked: Bool
    public var published: Bool
    /// Models folder; nil until the engine has returned it.
    public var modelsDir: String?
    /// Plaintext API key, nil when there is none.
    public var apiKey: String?
    public var needsRestart: Bool
    public var lastError: String?
    /// The server does not respond to the last read.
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

/// Content of the key renewal confirmation, as a native alert presents it.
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
                    Text(Copy.renewKeyTitle)
                        .font(.headline)
                    Text(Copy.renewKeyMessage)
                        .font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack {
                Spacer()
                Button(Copy.cancel, action: onCancel)
                    .keyboardShortcut(.defaultAction)
                Button(Copy.renew, role: .destructive, action: onRenew)
            }
        }
        .padding(16)
        .frame(width: 330, alignment: .leading)
    }
}

/// "Settings" section of the dashboard, always visible. Each switch reflects the received value, never local state.
struct SettingsSection: View {
    let panel: SettingsPanel
    /// Displayed language choice, and its change: this is an app setting, not an engine one.
    let language: Language
    let onLanguage: (Language) -> Void
    /// Shows the restart banner here (false when the cluster already shows it).
    let showRestart: Bool
    let onLaunchAtLogin: (Bool) -> Void
    let onAutoload: (Bool) -> Void
    let onBatch: (Bool) -> Void
    let onChooseModelsDir: () -> Void
    let onPublish: (Bool) -> Void
    /// "Generate": draws a new key (confirmed here if a key already exists).
    let onRenewKey: () -> Void
    /// "Paste…" then "Save": the entered key, trimmed by the caller.
    let onPasteKey: (String) -> Void
    /// "None" after confirmation: clears the key.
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
         onOpenSource: @escaping () -> Void,
         language: Language, onLanguage: @escaping (Language) -> Void) {
        self.panel = panel
        self.language = language
        self.onLanguage = onLanguage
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
            languageRow
            launchRow
            SettingToggle(title: Copy.reloadLastModel, isOn: panel.autoload, onChange: onAutoload)
            SettingToggle(
                title: Copy.continuousBatch,
                isOn: panel.batch,
                enabled: !panel.batchLocked,
                onChange: onBatch
            )
            Text(panel.batchLocked ? Copy.unloadToChangeSetting : Copy.batchHelp)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
            modelsDirRow
            SettingToggle(title: Copy.publishOnNetwork, isOn: panel.published, onChange: onPublish)
            Text(Copy.publishHelp)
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
                Text(Copy.engineUnreachable)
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
        .confirmationDialog(Copy.renewKeyTitle, isPresented: $confirmRenew, titleVisibility: .visible) {
            Button(Copy.renew, role: .destructive, action: onRenewKey)
            Button(Copy.cancel, role: .cancel) {}
        } message: {
            Text(Copy.renewKeyMessage)
        }
        .confirmationDialog(Copy.clearKeyTitle, isPresented: $confirmClear, titleVisibility: .visible) {
            Button(Copy.clear, role: .destructive, action: onClearKey)
            Button(Copy.cancel, role: .cancel) {}
        } message: {
            Text(Copy.clearKeyMessage)
        }
    }

    /// Sends the pasted key (trimmed) then closes the field. Empty text is not sent.
    private func savePasted() {
        let key = pastedKey.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty else {
            return
        }
        onPasteKey(key)
        pastedKey = ""
        pasting = false
    }

    /// Interface language choice: "System", "Français" or "English".
    private var languageRow: some View {
        HStack(spacing: 8) {
            Text(Copy.languageTitle)
                .font(.callout)
                .frame(maxWidth: .infinity, alignment: .leading)
            Picker(Copy.languageTitle, selection: Binding(get: { language }, set: { onLanguage($0) })) {
                Text(Copy.languageSystem).tag(Language.system)
                Text(Copy.languageFrench).tag(Language.fr)
                Text(Copy.languageEnglish).tag(Language.en)
            }
            .labelsHidden()
            .pickerStyle(.menu)
            .controlSize(.small)
            .fixedSize()
        }
    }

    private var launchRow: some View {
        VStack(alignment: .leading, spacing: 2) {
            SettingToggle(
                title: Copy.launchAtLogin,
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

    /// Label, then path truncated in the middle and "Choose…" on the next line.
    private var modelsDirRow: some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(Copy.modelsFolder)
                .font(.callout)
            HStack(spacing: 8) {
                Text(panel.modelsDir ?? Copy.notSet)
                    .font(.caption.monospaced())
                    .foregroundStyle(.secondary)
                    .lineLimit(1)
                    .truncationMode(.middle)
                    .textSelection(.enabled)
                    .help(panel.modelsDir ?? "")
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button(Copy.choose, action: onChooseModelsDir)
                    .controlSize(.small)
            }
        }
    }

    /// Masked key, eye, copy; on the second line: None, Paste…, Generate. "Paste…" opens a field
    /// below the line. Published without a key: a warning.
    private var keyRows: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .center, spacing: 8) {
                Text(Copy.apiKey)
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
                    .help(revealed ? Copy.hideKey : Copy.showKey)
                    CopyButton(value: key, help: Copy.copyKey)
                } else {
                    Text(Copy.noKey)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
            HStack(spacing: 6) {
                Spacer()
                Button(Copy.none) {
                    confirmClear = true
                }
                .controlSize(.small)
                .disabled(panel.apiKey == nil)
                Button(Copy.paste) {
                    pasting.toggle()
                }
                .controlSize(.small)
                Button(Copy.generate) {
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
                    SecureField(Copy.apiKey, text: $pastedKey)
                        .textFieldStyle(.roundedBorder)
                        .font(.caption.monospaced())
                        .onSubmit(savePasted)
                    Button(Copy.save, action: savePasted)
                        .controlSize(.small)
                        .disabled(pastedKey.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty)
                    Button(Copy.cancel) {
                        pastedKey = ""
                        pasting = false
                    }
                    .controlSize(.small)
                }
            }
            if panel.published && panel.apiKey == nil {
                Text(Copy.publishedWithoutKey)
                    .font(.caption)
                    .foregroundStyle(.orange)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }
}

/// At the very bottom of "Settings": links to third-party licenses and the source code (AGPL v3).
/// "Licenses" is disabled as long as the THIRD-PARTY-LICENSES.txt file is not in the app.
struct LegalRow: View {
    let licensesAvailable: Bool
    let onOpenLicenses: () -> Void
    let onOpenSource: () -> Void

    var body: some View {
        VStack(alignment: .leading, spacing: 2) {
            HStack(spacing: 8) {
                Text(Copy.licensesAndSources)
                    .font(.callout)
                    .frame(maxWidth: .infinity, alignment: .leading)
                Button(Copy.licenses, action: onOpenLicenses)
                    .buttonStyle(.link)
                    .disabled(!licensesAvailable)
                    .help(licensesAvailable ? Copy.openLicenses : Copy.availableInInstalledApp)
                Button(Copy.sourceCode, action: onOpenSource)
                    .buttonStyle(.link)
                    .help(Copy.openRepository)
            }
            .controlSize(.small)
            Text(Copy.agplLicense)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}

/// A "label — native switch" row, switch aligned to the right. Reflects `isOn`.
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
