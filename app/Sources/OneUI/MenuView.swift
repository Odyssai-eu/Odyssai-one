import OneKit
import SwiftUI

/// Hauteur maximale du menu, en points. Au-delà, le contenu au-dessus de « Quitter » défile.
let menuMaxHeight: CGFloat = 640

/// Contenu du menu : en-tête, état, infos, commandes, mode, grappe (replica), activité, Modèles, Quitter.
/// La vue ne lit aucun objet observable : les données arrivent par paramètres, les actions repartent par fermetures.
public struct MenuView: View {
    /// Processus du serveur (démarrage, marche, panne…).
    public var engine: EngineState
    /// Tableau de bord, présent quand le serveur tourne (même si injoignable : `state` est alors nil).
    public var dashboard: Dashboard?
    public var events: [ActivityEvent]
    public var version: String
    /// Message de la dernière commande échouée.
    public var commandError: String?
    /// Une commande ou un changement de mode est en cours.
    public var busy: Bool
    /// Bloc « Grappe » ; affiché seulement quand le serveur est en mode replica.
    public var replica: ReplicaPanel?
    public var onCommand: (Command) -> Void
    public var onMode: (String) -> Void
    public var onModels: () -> Void
    public var onRestart: () -> Void
    public var onQuit: () -> Void
    /// Confirmée dans l'alerte de passage en mode replica : appelle la séquence de bascule.
    public var onEnterReplica: () -> Void
    public var onRole: (String) -> Void
    public var onNewPairingCode: () -> Void
    public var onJoin: (Peer, String) -> Void
    public var onLeave: () -> Void
    /// Bloc « Réglages » ; absent quand l'app n'a pas de store de réglages.
    public var settings: SettingsPanel?
    /// Section dépliée à l'ouverture (captures et tests visuels).
    public var settingsExpanded: Bool
    /// Clé affichée en clair à l'ouverture (captures).
    public var settingsRevealed: Bool
    public var onLaunchAtLogin: (Bool) -> Void
    public var onAutoload: (Bool) -> Void
    /// « Choisir… » à côté du dossier des modèles.
    public var onChooseModelsDir: () -> Void
    public var onPublish: (Bool) -> Void
    public var onRenewKey: () -> Void
    public var onCreateKey: () -> Void
    public var onSettingsRestart: () -> Void
    /// Le fichier THIRD-PARTY-LICENSES.txt existe dans l'app installée.
    public var licensesAvailable: Bool
    public var onOpenLicenses: () -> Void
    public var onOpenSource: () -> Void

    @State private var confirmReplica = false
    @State private var contentHeight: CGFloat = 0
    @State private var footerHeight: CGFloat = 0

    public init(
        engine: EngineState,
        dashboard: Dashboard?,
        events: [ActivityEvent],
        version: String,
        commandError: String?,
        busy: Bool,
        replica: ReplicaPanel? = nil,
        onCommand: @escaping (Command) -> Void,
        onMode: @escaping (String) -> Void,
        onModels: @escaping () -> Void,
        onRestart: @escaping () -> Void,
        onQuit: @escaping () -> Void,
        onEnterReplica: @escaping () -> Void = {},
        onRole: @escaping (String) -> Void = { _ in },
        onNewPairingCode: @escaping () -> Void = {},
        onJoin: @escaping (Peer, String) -> Void = { _, _ in },
        onLeave: @escaping () -> Void = {},
        settings: SettingsPanel? = nil,
        settingsExpanded: Bool = false,
        settingsRevealed: Bool = false,
        onLaunchAtLogin: @escaping (Bool) -> Void = { _ in },
        onAutoload: @escaping (Bool) -> Void = { _ in },
        onChooseModelsDir: @escaping () -> Void = {},
        onPublish: @escaping (Bool) -> Void = { _ in },
        onRenewKey: @escaping () -> Void = {},
        onCreateKey: @escaping () -> Void = {},
        onSettingsRestart: @escaping () -> Void = {},
        licensesAvailable: Bool = false,
        onOpenLicenses: @escaping () -> Void = {},
        onOpenSource: @escaping () -> Void = {}
    ) {
        self.engine = engine
        self.dashboard = dashboard
        self.events = events
        self.version = version
        self.commandError = commandError
        self.busy = busy
        self.replica = replica
        self.onCommand = onCommand
        self.onMode = onMode
        self.onModels = onModels
        self.onRestart = onRestart
        self.onQuit = onQuit
        self.onEnterReplica = onEnterReplica
        self.onRole = onRole
        self.onNewPairingCode = onNewPairingCode
        self.onJoin = onJoin
        self.onLeave = onLeave
        self.settings = settings
        self.settingsExpanded = settingsExpanded
        self.settingsRevealed = settingsRevealed
        self.onLaunchAtLogin = onLaunchAtLogin
        self.onAutoload = onAutoload
        self.onChooseModelsDir = onChooseModelsDir
        self.onPublish = onPublish
        self.onRenewKey = onRenewKey
        self.onCreateKey = onCreateKey
        self.onSettingsRestart = onSettingsRestart
        self.licensesAvailable = licensesAvailable
        self.onOpenLicenses = onOpenLicenses
        self.onOpenSource = onOpenSource
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            ScrollView(.vertical) {
                sections
                    .background(GeometryReader { proxy in
                        Color.clear.preference(key: ContentHeightKey.self, value: proxy.size.height)
                    })
            }
            .frame(height: scrollHeight)
            .onPreferenceChange(ContentHeightKey.self) { contentHeight = $0 }
            footer
                .background(GeometryReader { proxy in
                    Color.clear.preference(key: FooterHeightKey.self, value: proxy.size.height)
                })
                .onPreferenceChange(FooterHeightKey.self) { footerHeight = $0 }
        }
        .padding(12)
        .frame(width: 320, alignment: .leading)
        .alert(ReplicaCopy.title, isPresented: $confirmReplica) {
            Button(ReplicaCopy.cancel, role: .cancel) {}
            Button(ReplicaCopy.activate, action: onEnterReplica)
        } message: {
            Text(ReplicaCopy.message)
        }
    }

    /// Hauteur de la zone défilante : le contenu, plafonné pour que le menu entier tienne dans 640 points
    /// (marges de 12 points de chaque côté, 10 points d'espacement, pied de menu mesuré).
    private var scrollHeight: CGFloat? {
        guard contentHeight > 0 else {
            return nil
        }
        let available = menuMaxHeight - 24 - 10 - footerHeight
        return min(contentHeight, available)
    }

    /// Tout ce qui est au-dessus de « Quitter ».
    private var sections: some View {
        VStack(alignment: .leading, spacing: 10) {
            header
            if let dashboard {
                VStack(alignment: .leading, spacing: 6) {
                    InfoRow(label: "Mode", value: dashboard.modeText)
                    InfoRow(label: "Modèle", value: dashboard.modelText)
                    InfoRow(label: "File", value: dashboard.queueValue)
                    InfoRow(label: "Débit", value: dashboard.tpsText)
                    InfoRow(label: "RAM", value: dashboard.memoryValue)
                    EndpointRow(text: dashboard.endpointText, endpoint: dashboard.state?.endpoint ?? "")
                    if let error = dashboard.errorText {
                        Text(error)
                            .font(.caption)
                            .foregroundStyle(.red)
                            .lineLimit(3)
                            .frame(maxWidth: .infinity, alignment: .leading)
                    }
                }
                CommandRow(
                    available: Commands.available(for: dashboard.state),
                    busy: busy,
                    onCommand: onCommand
                )
                if let commandError {
                    Text(commandError)
                        .font(.caption)
                        .foregroundStyle(.red)
                        .lineLimit(3)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
                ModeSelector(state: dashboard.state, busy: busy, onMode: requestMode)
                if let replica, dashboard.state?.mode == "replica" {
                    Divider()
                    ReplicaSection(
                        panel: replica,
                        onRole: onRole,
                        onNewCode: onNewPairingCode,
                        onJoin: onJoin,
                        onLeave: onLeave,
                        onRestart: onRestart
                    )
                }
                Divider()
                Text("Activité")
                    .font(.subheadline.bold())
                ActivityList(events: events)
            } else {
                EngineStatusView(state: engine, onRestart: onRestart)
            }
            Divider()
            ModelsRow(action: onModels)
            if let settings {
                Divider()
                SettingsSection(
                    panel: settings,
                    // Le bandeau de la grappe couvre le même drapeau : il ne s'affiche qu'une fois.
                    showRestart: settings.needsRestart && !(replicaShown && (replica?.needsRestart ?? false)),
                    expanded: settingsExpanded,
                    revealed: settingsRevealed,
                    onLaunchAtLogin: onLaunchAtLogin,
                    onAutoload: onAutoload,
                    onChooseModelsDir: onChooseModelsDir,
                    onPublish: onPublish,
                    onRenewKey: onRenewKey,
                    onCreateKey: onCreateKey,
                    onRestart: onSettingsRestart,
                    licensesAvailable: licensesAvailable,
                    onOpenLicenses: onOpenLicenses,
                    onOpenSource: onOpenSource
                )
            }
        }
    }

    /// Le bloc « Grappe » est affiché (mode replica).
    private var replicaShown: Bool {
        replica != nil && dashboard?.state?.mode == "replica"
    }

    /// Pied fixe : « Quitter », toujours visible.
    private var footer: some View {
        VStack(alignment: .leading, spacing: 10) {
            Divider()
            QuitRow(action: onQuit)
        }
    }

    /// Le passage en replica ouvre d'abord la confirmation ; les autres modes changent tout de suite.
    private func requestMode(_ mode: String) {
        if mode == "replica" {
            confirmReplica = true
        } else {
            onMode(mode)
        }
    }

    private var header: some View {
        VStack(alignment: .leading, spacing: 4) {
            HStack(alignment: .firstTextBaseline) {
                Text("Odyssai-one")
                    .font(.headline)
                Spacer()
                Text(version)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            HStack(spacing: 6) {
                Image(systemName: "circle.fill")
                    .font(.caption)
                    .foregroundStyle(status.tint)
                Text(status.text)
                    .font(.caption)
            }
        }
    }

    /// Pastille et libellé : ceux du tableau de bord quand il est présent, sinon ceux du processus.
    private var status: (text: String, tint: Color) {
        if let dashboard {
            return (dashboard.statusText, dashboard.health.tint)
        }
        return (engine.label, engine.tint)
    }
}

private struct ContentHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

private struct FooterHeightKey: PreferenceKey {
    static let defaultValue: CGFloat = 0

    static func reduce(value: inout CGFloat, nextValue: () -> CGFloat) {
        value = max(value, nextValue())
    }
}

/// Ligne « Modèles… » : ouvre la fenêtre des modèles.
struct ModelsRow: View {
    let action: () -> Void

    var body: some View {
        Button(action: action) {
            HStack(spacing: 8) {
                Image(systemName: "square.stack.3d.up")
                    .frame(width: 16)
                Text("Modèles…")
                Spacer()
            }
            .contentShape(Rectangle())
        }
        .buttonStyle(.plain)
    }
}
