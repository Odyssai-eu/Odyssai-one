import OneKit
import SwiftUI

/// Valeurs de l'onglet Modèles : liste, recherche, dossier et invite en cours. Aucun objet observable.
public struct ModelsPanel: Equatable {
    public var rows: [ModelRow]
    public var search: String
    /// Dossier des modèles ; nil tant que le moteur ne l'a pas rendu.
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

/// Fenêtre « Odyssai-one » : tableau de bord complet, barre laterale et quatre onglets.
/// Vue pure : elle reçoit des valeurs et des fermetures, comme `MenuView`, et ne lit aucun objet observable.
public struct DashboardWindowView: View {
    /// Couleur d'accent de la fenêtre : le bleu de l'icône.
    static let accent = Color(red: 89 / 255, green: 196 / 255, blue: 230 / 255)

    public var engine: EngineState
    public var dashboard: Dashboard?
    public var events: [ActivityEvent]
    public var version: String
    /// Icône de l'app, en tête de la barre laterale.
    public var appIcon: Image?
    /// Dernière commande échouée, ou échec du passage en replica.
    public var commandError: String?
    /// Une commande ou un changement de mode est en cours.
    public var busy: Bool
    public var models: ModelsPanel
    /// Bloc « Grappe » ; présent seulement quand le serveur est en mode replica.
    public var replica: ReplicaPanel?
    /// Valeurs des réglages ; nil tant que le store n'existe pas.
    public var settings: SettingsPanel?
    /// Clé d'API affichée en clair à l'ouverture (captures).
    public var settingsRevealed: Bool
    /// Champ « Coller… » ouvert à l'ouverture (captures).
    public var settingsPasteOpened: Bool
    /// Le fichier THIRD-PARTY-LICENSES.txt existe dans l'app installée.
    public var licensesAvailable: Bool
    /// Choix de langue (« Système », « Français », « English ») affiché dans les réglages.
    public var language: Language
    public var onLanguage: (Language) -> Void

    public var onCommand: (Command) -> Void
    /// Décharge le modèle d'embeddings (carte « Embeddings » de la vue d'ensemble).
    public var onUnloadEmbeddings: () -> Void
    public var onMode: (String) -> Void
    public var onRestart: () -> Void
    /// Confirmée dans l'alerte de passage en mode replica : appelle la séquence de bascule.
    public var onEnterReplica: () -> Void
    public var onRole: (String) -> Void
    public var onNewPairingCode: () -> Void
    public var onJoin: (Peer, String) -> Void
    public var onLeave: () -> Void
    public var onLaunchAtLogin: (Bool) -> Void
    public var onAutoload: (Bool) -> Void
    /// Lot continu (« Lot continu » dans les réglages).
    public var onBatch: (Bool) -> Void
    /// « Choisir… » à côté du dossier des modèles.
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

    /// Onglet affiché ; choisi dans la barre laterale.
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
        // Les textes sont lus à la construction : un changement de langue recrée la vue, sans perdre l'onglet.
        .id(language)
        .alert(Copy.replicaModeTitle, isPresented: $confirmReplica) {
            Button(Copy.cancel, role: .cancel) {}
            Button(Copy.activate, action: onEnterReplica)
        } message: {
            Text(Copy.replicaModeMessage)
        }
    }

    // MARK: - Valeurs dérivées

    /// Valeurs affichées ; sans tableau de bord (processus arrêté), tout vaut « — ».
    private var metrics: Dashboard {
        dashboard ?? Dashboard(state: nil, memory: nil)
    }

    /// Pastille et libellé : ceux du tableau de bord quand il est présent, sinon ceux du processus.
    private var status: (text: String, tint: Color) {
        if let dashboard {
            return (dashboard.statusText, dashboard.health.tint)
        }
        return (engine.label, engine.tint)
    }

    /// Le passage en replica ouvre d'abord la confirmation ; les autres modes changent tout de suite.
    private func requestMode(_ mode: String) {
        if mode == "replica" {
            confirmReplica = true
        } else {
            onMode(mode)
        }
    }

    // MARK: - Barre laterale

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

    // MARK: - Détail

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

    /// Page défilante : titre de l'onglet, contenu aligné en haut à gauche, largeur plafonnée à 760 points.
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

    /// Onglet Modèles : pas de défilement externe, la liste remplit la zone.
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

    // MARK: - Vue d'ensemble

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

    /// Carte d'état : pastille et libellé, modèle, erreur ; le sélecteur de mode à droite.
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

    // MARK: - Grappe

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

    // MARK: - Réglages

    @ViewBuilder
    private var settingsContent: some View {
        if let settings {
            Card {
                SettingsSection(
                    panel: settings,
                    // Le bandeau de la grappe vit sur un autre onglet : celui-ci s'affiche toujours.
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
