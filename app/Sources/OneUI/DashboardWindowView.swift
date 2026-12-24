import OneKit
import SwiftUI

/// Values for the Models tab: list, search, folder and current prompt. No observable object.
public struct ModelsPanel: Equatable {
    public var rows: [ModelRow]
    public var search: String
    /// Models folder; nil until the engine has returned it.
    public var modelsDir: String?
    public var isUnreachable: Bool
    public var prompt: Prompt?

    public init(
        rows: [ModelRow] = [],
        search: String = "",
        modelsDir: String? = nil,
        isUnreachable: Bool = false,
        prompt: Prompt? = nil
    ) {
        self.rows = rows
        self.search = search
        self.modelsDir = modelsDir
        self.isUnreachable = isUnreachable
        self.prompt = prompt
    }
}

/// "Odyssai-one" window: full dashboard, sidebar and four tabs.
/// Pure view: it receives values and closures, like `MenuView`, and reads no observable object.
public struct DashboardWindowView: View {
    /// Window accent color: the blue of the icon.
    static let accent = Color(red: 89 / 255, green: 196 / 255, blue: 230 / 255)

    public var engine: EngineState
    public var dashboard: Dashboard?
    public var events: [ActivityEvent]
    public var version: String
    /// App icon, at the top of the sidebar.
    public var appIcon: Image?
    /// Last failed command, or failure to switch to replica.
    public var commandError: String?
    /// A command or mode change is in progress.
    public var busy: Bool
    public var models: ModelsPanel
    /// "Cluster" block; present only when the server is in replica mode.
    public var replica: ReplicaPanel?
    /// Settings values; nil until the store exists.
    public var settings: SettingsPanel?
    /// API key shown in clear on open (screenshots).
    public var settingsRevealed: Bool
    /// "Paste…" field opened on open (screenshots).
    public var settingsPasteOpened: Bool
    /// The THIRD-PARTY-LICENSES.txt file exists in the installed app.
    public var licensesAvailable: Bool
    /// Language choice ("System", "Français", "English") shown in settings.
    public var language: Language
    public var onLanguage: (Language) -> Void

    public var onCommand: (Command) -> Void
    /// Unloads the embeddings model ("Embeddings" card of the overview).
    public var onUnloadEmbeddings: () -> Void
    public var onMode: (String) -> Void
    public var onRestart: () -> Void
    /// Confirmed in the alert for switching to replica mode: calls the switch sequence.
    public var onEnterReplica: () -> Void
    public var onRole: (String) -> Void
    public var onNewPairingCode: () -> Void
    public var onJoin: (Peer, String) -> Void
    public var onLeave: () -> Void
    public var onLaunchAtLogin: (Bool) -> Void
    public var onAutoload: (Bool) -> Void
    /// Continuous batching ("Continuous batching" in settings).
    public var onBatch: (Bool) -> Void
    /// "Choose…" next to the models folder.
    public var onChooseModelsDir: () -> Void
    public var onPublish: (Bool) -> Void
    public var onRenewKey: () -> Void
    public var onPasteKey: (String) -> Void
    public var onClearKey: () -> Void
    public var onSettingsRestart: () -> Void
    public var onOpenLicenses: () -> Void
    public var onOpenSource: () -> Void
    public var onModelSearch: @MainActor @Sendable (String) -> Void
    public var onOpenModelsFolder: () -> Void
    public var onLoadModel: (String) -> Void
    public var onConfirmPrompt: () -> Void
    public var onDismissPrompt: () -> Void

    /// Displayed tab; chosen in the sidebar.
    @State private var section: DashboardSection
    @State private var confirmReplica = false

    public init(
        section: DashboardSection = .overview,
        engine: EngineState,
        dashboard: Dashboard?,
        events: [ActivityEvent],
        version: String,
        appIcon: Image? = nil,
        commandError: String? = nil,
        busy: Bool = false,
        models: ModelsPanel = ModelsPanel(),
        replica: ReplicaPanel? = nil,
        settings: SettingsPanel? = nil,
        settingsRevealed: Bool = false,
        settingsPasteOpened: Bool = false,
        licensesAvailable: Bool = false,
        language: Language = .system,
        onLanguage: @escaping (Language) -> Void = { _ in },
        onCommand: @escaping (Command) -> Void = { _ in },
        onUnloadEmbeddings: @escaping () -> Void = {},
        onMode: @escaping (String) -> Void = { _ in },
        onRestart: @escaping () -> Void = {},
        onEnterReplica: @escaping () -> Void = {},
        onRole: @escaping (String) -> Void = { _ in },
        onNewPairingCode: @escaping () -> Void = {},
        onJoin: @escaping (Peer, String) -> Void = { _, _ in },
        onLeave: @escaping () -> Void = {},
        onLaunchAtLogin: @escaping (Bool) -> Void = { _ in },
        onAutoload: @escaping (Bool) -> Void = { _ in },
        onBatch: @escaping (Bool) -> Void = { _ in },
        onChooseModelsDir: @escaping () -> Void = {},
        onPublish: @escaping (Bool) -> Void = { _ in },
        onRenewKey: @escaping () -> Void = {},
        onPasteKey: @escaping (String) -> Void = { _ in },
        onClearKey: @escaping () -> Void = {},
        onSettingsRestart: @escaping () -> Void = {},
        onOpenLicenses: @escaping () -> Void = {},
        onOpenSource: @escaping () -> Void = {},
        onModelSearch: @escaping @MainActor @Sendable (String) -> Void = { _ in },
        onOpenModelsFolder: @escaping () -> Void = {},
        onLoadModel: @escaping (String) -> Void = { _ in },
        onConfirmPrompt: @escaping () -> Void = {},
        onDismissPrompt: @escaping () -> Void = {}
    ) {
        self.engine = engine
        self.dashboard = dashboard
        self.events = events
        self.version = version
        self.appIcon = appIcon
        self.commandError = commandError
        self.busy = busy
        self.models = models
        self.replica = replica
        self.settings = settings
        self.settingsRevealed = settingsRevealed
        self.settingsPasteOpened = settingsPasteOpened
        self.licensesAvailable = licensesAvailable
        self.language = language
        self.onLanguage = onLanguage
        self.onCommand = onCommand
        self.onUnloadEmbeddings = onUnloadEmbeddings
        self.onMode = onMode
        self.onRestart = onRestart
        self.onEnterReplica = onEnterReplica
        self.onRole = onRole
        self.onNewPairingCode = onNewPairingCode
        self.onJoin = onJoin
        self.onLeave = onLeave
        self.onLaunchAtLogin = onLaunchAtLogin
        self.onAutoload = onAutoload
        self.onBatch = onBatch
        self.onChooseModelsDir = onChooseModelsDir
        self.onPublish = onPublish
        self.onRenewKey = onRenewKey
        self.onPasteKey = onPasteKey
        self.onClearKey = onClearKey
        self.onSettingsRestart = onSettingsRestart
        self.onOpenLicenses = onOpenLicenses
        self.onOpenSource = onOpenSource
        self.onModelSearch = onModelSearch
        self.onOpenModelsFolder = onOpenModelsFolder
        self.onLoadModel = onLoadModel
        self.onConfirmPrompt = onConfirmPrompt
        self.onDismissPrompt = onDismissPrompt
        _section = State(initialValue: section)
    }

    public var body: some View {
        NavigationSplitView {
            sidebar
                .navigationSplitViewColumnWidth(min: 200, ideal: 200, max: 200)
        } detail: {
            detail
        }
        .tint(Self.accent)
        .frame(minWidth: 820, minHeight: 560)
        // Texts are read at construction: a language change recreates the view without losing the tab.
        .id(language)
        .alert(Copy.replicaModeTitle, isPresented: $confirmReplica) {
            Button(Copy.cancel, role: .cancel) {}
            Button(Copy.activate, action: onEnterReplica)
        } message: {
            Text(Copy.replicaModeMessage)
        }
    }

    // MARK: - Derived values

    /// Displayed values; without a dashboard (process stopped), everything is "—".
    private var metrics: Dashboard {
        dashboard ?? Dashboard(state: nil, memory: nil)
    }

    /// Dot and label: those of the dashboard when present, otherwise those of the process.
    private var status: (text: String, tint: Color) {
        if let dashboard {
            return (dashboard.statusText, dashboard.health.tint)
        }
        return (engine.label, engine.tint)
    }

    /// Switching to replica first opens the confirmation; the other modes change immediately.
    private func requestMode(_ mode: String) {
        if mode == "replica" {
            confirmReplica = true
        } else {
            onMode(mode)
        }
    }

    // MARK: - Sidebar

    private var sidebar: some View {
        VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 4) {
                icon
                    .frame(width: 48, height: 48)
                Text("Odyssai-one")
                    .font(.headline)
                    .padding(.top, 6)
                Text(version)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(.horizontal, 16)
            .padding(.top, 12)
            .padding(.bottom, 8)
            List(selection: selectionBinding) {
                ForEach(DashboardSection.allCases) { item in
                    Label(item.title, systemImage: item.symbol)
                        .tag(item)
                }
            }
            .listStyle(.sidebar)
            HStack(spacing: 6) {
                Image(systemName: "circle.fill")
                    .font(.caption)
                    .foregroundStyle(status.tint)
                Text(status.text)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            .padding(12)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    @ViewBuilder
    private var icon: some View {
        if let appIcon {
            appIcon
                .resizable()
                .aspectRatio(contentMode: .fit)
        } else {
            Image(systemName: "circle.hexagongrid.fill")
                .resizable()
                .aspectRatio(contentMode: .fit)
                .foregroundStyle(Self.accent)
        }
    }

    private var selectionBinding: Binding<DashboardSection?> {
        Binding(
            get: { section },
            set: { value in
                if let value {
                    section = value
                }
            }
        )
    }

    // MARK: - Detail

    @ViewBuilder
    private var detail: some View {
        switch section {
        case .overview:
            page(DashboardSection.overview.title) {
                overview
            }
        case .models:
            modelsPage
        case .cluster:
            page(DashboardSection.cluster.title) {
                cluster
            }
        case .settings:
            page(DashboardSection.settings.title) {
                settingsContent
            }
        }
    }

    /// Scrolling page: tab title, content aligned top-left, width capped at 760 points.
    private func page<Content: View>(_ title: String, @ViewBuilder content: () -> Content) -> some View {
        ScrollView(.vertical) {
            VStack(alignment: .leading, spacing: 16) {
                Text(title)
                    .font(.title2.weight(.semibold))
                content()
            }
            .frame(maxWidth: 760, alignment: .leading)
            .padding(24)
            .frame(maxWidth: .infinity, alignment: .topLeading)
        }
    }

    /// Models tab: no outer scrolling, the list fills the area.
    private var modelsPage: some View {
        VStack(alignment: .leading, spacing: 16) {
            Text(DashboardSection.models.title)
                .font(.title2.weight(.semibold))
            ModelsWindowView(
                rows: models.rows,
                search: models.search,
                modelsDir: models.modelsDir,
                isUnreachable: models.isUnreachable,
                prompt: models.prompt,
                onSearch: onModelSearch,
                onOpenFolder: onOpenModelsFolder,
                onLoad: onLoadModel,
                onConfirmPrompt: onConfirmPrompt,
                onDismissPrompt: onDismissPrompt
            )
        }
        .frame(maxWidth: 760, maxHeight: .infinity, alignment: .topLeading)
        .padding(24)
        .frame(maxWidth: .infinity, maxHeight: .infinity, alignment: .topLeading)
    }

    // MARK: - Overview

    private var overview: some View {
        VStack(alignment: .leading, spacing: 16) {
            stateCard
            TileGrid() {
                MetricTile(label: Copy.throughput, value: metrics.throughputText)
                MetricTile(label: Copy.queue, value: metrics.queueValue)
                MetricTile(label: Copy.ram, value: metrics.memoryValue)
                MetricTile(
                    label: Copy.endpoint,
                    value: metrics.endpointText,
                    monospaced: true,
                    copyValue: metrics.state?.endpoint,
                    copyHelp: Copy.copyEndpoint
                )
            }
            CommandRow(
                available: Commands.available(for: dashboard?.state),
                busy: busy,
                onCommand: onCommand
            )
            if let commandError {
                errorLine(commandError)
            }
            if dashboard != nil {
                LiveActivityCard(dashboard: metrics)
            }
            if metrics.embeddings != nil {
                EmbeddingsCard(dashboard: metrics, busy: busy, onUnload: onUnloadEmbeddings)
            }
            journalCard
        }
    }

    /// State card: dot and label, model, error; the mode selector on the right.
    private var stateCard: some View {
        Card {
            HStack(alignment: .center, spacing: 16) {
                VStack(alignment: .leading, spacing: 6) {
                    HStack(spacing: 8) {
                        Image(systemName: "circle.fill")
                            .font(.caption)
                            .foregroundStyle(status.tint)
                        Text(status.text)
                            .font(.title3)
                    }
                    if dashboard != nil {
                        Text(metrics.modelText)
                            .font(.callout)
                            .foregroundStyle(.secondary)
                            .lineLimit(1)
                            .truncationMode(.middle)
                            .textSelection(.enabled)
                        if let draft = metrics.draftText {
                            Text(draft)
                                .font(.caption.bold())
                                .foregroundStyle(.green)
                        }
                        if let attribution = metrics.attributionText {
                            AttributionText(attribution)
                        }
                        if let errorText = metrics.errorText {
                            errorLine(errorText)
                        }
                    } else {
                        EngineStatusView(state: engine, onRestart: onRestart)
                    }
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                if dashboard != nil {
                    ModeSelector(state: dashboard?.state, busy: busy, onMode: requestMode)
                        .frame(width: 260)
                }
            }
        }
    }

    private var journalCard: some View {
        Card {
            VStack(alignment: .leading, spacing: 8) {
                Text(Copy.journal)
                    .font(.subheadline.bold())
                ActivityList(events: events)
            }
        }
    }

    private func errorLine(_ text: String) -> some View {
        Text(text)
            .font(.caption)
            .foregroundStyle(.red)
            .lineLimit(3)
            .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Cluster

    @ViewBuilder
    private var cluster: some View {
        if let replica {
            Card {
                ReplicaSection(
                    panel: replica,
                    onRole: onRole,
                    onNewCode: onNewPairingCode,
                    onJoin: onJoin,
                    onLeave: onLeave,
                    onRestart: onRestart
                )
            }
        } else if dashboard?.state?.mode == "replica" {
            Card {
                Text(Copy.clusterLoading)
                    .foregroundStyle(.secondary)
            }
        } else {
            Card {
                VStack(alignment: .leading, spacing: 12) {
                    Text(Copy.replicaModeOff)
                        .foregroundStyle(.secondary)
                    Button(Copy.enableReplicaMode) {
                        requestMode("replica")
                    }
                    .buttonStyle(.bordered)
                }
            }
        }
    }

    // MARK: - Settings

    @ViewBuilder
    private var settingsContent: some View {
        if let settings {
            Card {
                SettingsSection(
                    panel: settings,
                    // The cluster banner lives on another tab: this one is always shown.
                    showRestart: settings.needsRestart,
                    revealed: settingsRevealed,
                    pasteOpened: settingsPasteOpened,
                    onLaunchAtLogin: onLaunchAtLogin,
                    onAutoload: onAutoload,
                    onBatch: onBatch,
                    onChooseModelsDir: onChooseModelsDir,
                    onPublish: onPublish,
                    onRenewKey: onRenewKey,
                    onPasteKey: onPasteKey,
                    onClearKey: onClearKey,
                    onRestart: onSettingsRestart,
                    licensesAvailable: licensesAvailable,
                    onOpenLicenses: onOpenLicenses,
                    onOpenSource: onOpenSource,
                    language: language,
                    onLanguage: onLanguage
                )
            }
        } else {
            Text(Copy.settingsUnavailable)
                .foregroundStyle(.secondary)
        }
    }
}
