import OneKit
import SwiftUI

/// Values displayed by the "Cluster" block. No reference to an observable object: the view only reads this.
public struct ReplicaPanel: Sendable, Equatable {
    /// `master` ou `replica`.
    public var role: String
    /// Cluster label; empty if not paired.
    public var cluster: String
    public var rows: [ReplicaRow]
    public var masters: [Peer]
    public var pairing: PairingCode?
    public var syncText: String?
    public var lastError: String?
    public var needsRestart: Bool
    /// True while a model is loaded: the role cannot be changed.
    public var roleLocked: Bool
    /// Code entered initially (sample value for screenshots).
    public var draftCode: String
    /// Name of the master selected initially.
    public var selectedMaster: String?

    public init(
        role: String = "",
        cluster: String = "",
        rows: [ReplicaRow] = [],
        masters: [Peer] = [],
        pairing: PairingCode? = nil,
        syncText: String? = nil,
        lastError: String? = nil,
        needsRestart: Bool = false,
        roleLocked: Bool = false,
        draftCode: String = "",
        selectedMaster: String? = nil
    ) {
        self.role = role
        self.cluster = cluster
        self.rows = rows
        self.masters = masters
        self.pairing = pairing
        self.syncText = syncText
        self.lastError = lastError
        self.needsRestart = needsRestart
        self.roleLocked = roleLocked
        self.draftCode = draftCode
        self.selectedMaster = selectedMaster
    }
}

/// Content of the confirmation for switching to replica mode, as a native alert presents it.
public struct ReplicaConfirmView: View {
    public let onCancel: () -> Void
    public let onActivate: () -> Void

    public init(onCancel: @escaping () -> Void, onActivate: @escaping () -> Void) {
        self.onCancel = onCancel
        self.onActivate = onActivate
    }

    public var body: some View {
        VStack(alignment: .leading, spacing: 14) {
            HStack(alignment: .top, spacing: 12) {
                Image(systemName: "network")
                    .font(.system(size: 30))
                    .foregroundStyle(.secondary)
                VStack(alignment: .leading, spacing: 6) {
                    Text(Copy.replicaModeTitle)
                        .font(.headline)
                    Text(Copy.replicaModeMessage)
                        .font(.callout)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }
            HStack {
                Spacer()
                Button(Copy.cancel, action: onCancel)
                    .keyboardShortcut(.defaultAction)
                Button(Copy.activate, action: onActivate)
            }
        }
        .padding(16)
        .frame(width: 330, alignment: .leading)
    }
}

extension ReplicaRow.Tone {
    var color: Color {
        switch self {
        case .ok: .green
        case .progress: .orange
        case .warning: .yellow
        case .error: .red
        case .idle: .gray
        }
    }
}

/// Content of the "Cluster" tab, visible only in replica mode.
struct ReplicaSection: View {
    let panel: ReplicaPanel
    let onRole: (String) -> Void
    let onNewCode: () -> Void
    let onJoin: (Peer, String) -> Void
    let onLeave: () -> Void
    let onRestart: () -> Void

    @State private var selectedMaster: String?
    @State private var code: String
    @State private var confirmLeave = false

    init(panel: ReplicaPanel, onRole: @escaping (String) -> Void, onNewCode: @escaping () -> Void,
         onJoin: @escaping (Peer, String) -> Void, onLeave: @escaping () -> Void, onRestart: @escaping () -> Void) {
        self.panel = panel
        self.onRole = onRole
        self.onNewCode = onNewCode
        self.onJoin = onJoin
        self.onLeave = onLeave
        self.onRestart = onRestart
        _selectedMaster = State(initialValue: panel.selectedMaster)
        _code = State(initialValue: panel.draftCode)
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 8) {
            if panel.needsRestart {
                RestartBanner(action: onRestart)
            }
            roleRow
            if panel.roleLocked {
                Text(Copy.unloadToChangeRole)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
            if panel.role == "master" {
                masterContent
            } else if panel.role == "replica" {
                if panel.cluster.isEmpty {
                    joinContent
                } else {
                    pairedContent
                }
            }
            if let error = panel.lastError {
                Text(error)
                    .font(.caption)
                    .foregroundStyle(.red)
                    .lineLimit(3)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private var roleRow: some View {
        HStack(alignment: .firstTextBaseline, spacing: 8) {
            Text(Copy.role)
                .font(.caption)
                .foregroundStyle(.secondary)
                .frame(width: 64, alignment: .leading)
            Picker(Copy.role, selection: Binding(
                get: { panel.role },
                set: { value in
                    if value != panel.role {
                        onRole(value)
                    }
                }
            )) {
                Text(Copy.master).tag("master")
                Text(Copy.replica).tag("replica")
            }
            .pickerStyle(.segmented)
            .labelsHidden()
            .disabled(panel.roleLocked)
            .help(panel.roleLocked ? Copy.unloadToChangeRole : "")
        }
    }

    // MARK: - Master

    private var masterContent: some View {
        VStack(alignment: .leading, spacing: 8) {
            pairingBlock
            Text(Copy.replicas)
                .font(.caption.bold())
                .foregroundStyle(.secondary)
            if panel.rows.isEmpty {
                Text(Copy.replicaNone)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                ForEach(panel.rows) { row in
                    ReplicaRowView(row: row)
                }
            }
        }
    }

    @ViewBuilder
    private var pairingBlock: some View {
        if let pairing = panel.pairing {
            VStack(alignment: .leading, spacing: 4) {
                Text(PairingFormat.grouped(pairing.code))
                    .font(.system(.title2, design: .monospaced).weight(.semibold))
                    .textSelection(.enabled)
                TimelineView(.periodic(from: .now, by: 1)) { context in
                    let now = context.date.timeIntervalSince1970
                    let expired = PairingFormat.isExpired(expiresAt: pairing.expiresAt, now: now)
                    let left = PairingFormat.remaining(expiresAt: pairing.expiresAt, now: now)
                    Text(expired ? Copy.codeExpired : Copy.codeValidFor(left))
                        .font(.caption)
                        .foregroundStyle(.secondary)
                        .monospacedDigit()
                }
                Button(Copy.newCode, action: onNewCode)
                    .controlSize(.small)
            }
        } else {
            Button(Copy.pairingCode, action: onNewCode)
                .controlSize(.small)
        }
    }

    // MARK: - Unpaired replica

    private var selectedPeer: Peer? {
        panel.masters.first { $0.name == selectedMaster }
    }

    private var joinContent: some View {
        VStack(alignment: .leading, spacing: 8) {
            Text(Copy.mastersFound)
                .font(.caption.bold())
                .foregroundStyle(.secondary)
            if panel.masters.isEmpty {
                Text(Copy.noMasterFound)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            } else {
                Picker(Copy.master, selection: $selectedMaster) {
                    ForEach(panel.masters) { peer in
                        Text("\(peer.name) (\(peer.host))").tag(Optional(peer.name))
                    }
                }
                .pickerStyle(.radioGroup)
                .labelsHidden()
            }
            HStack(spacing: 8) {
                Text(Copy.code)
                    .font(.caption)
                    .foregroundStyle(.secondary)
                    .frame(width: 64, alignment: .leading)
                TextField("12345678", text: $code)
                    .textFieldStyle(.roundedBorder)
                    .font(.body.monospaced())
            }
            Button(Copy.join) {
                if let peer = selectedPeer {
                    onJoin(peer, code)
                }
            }
            .disabled(selectedPeer == nil || PairingFormat.normalize(code) == nil)
        }
    }

    // MARK: - Paired replica

    private var pairedContent: some View {
        VStack(alignment: .leading, spacing: 6) {
            Text(Copy.clusterName(panel.cluster))
                .font(.caption.bold())
            if let syncText = panel.syncText {
                Text(syncText)
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }
            Button(Copy.leaveCluster, role: .destructive) {
                confirmLeave = true
            }
            .controlSize(.small)
            .confirmationDialog(Copy.leaveClusterQuestion, isPresented: $confirmLeave, titleVisibility: .visible) {
                Button(Copy.leaveCluster, role: .destructive, action: onLeave)
                Button(Copy.cancel, role: .cancel) {}
            } message: {
                Text(Copy.leaveClusterDetail)
            }
        }
    }
}

/// Orange banner "Engine restart required" with its button. Shared by the cluster and the settings.
struct RestartBanner: View {
    let action: () -> Void

    var body: some View {
        HStack(spacing: 8) {
            Image(systemName: "exclamationmark.triangle.fill")
                .foregroundStyle(.orange)
            Text(Copy.restartNeeded)
                .font(.caption)
                .lineLimit(2)
            Spacer(minLength: 4)
            Button(Copy.restart, action: action)
                .controlSize(.small)
        }
        .padding(8)
        .background(RoundedRectangle(cornerRadius: 6).fill(Color.orange.opacity(0.15)))
    }
}

/// A replica row: dot, name, status, thin bar during sync, detail.
struct ReplicaRowView: View {
    let row: ReplicaRow

    var body: some View {
        HStack(alignment: .top, spacing: 8) {
            Circle()
                .fill(row.tone.color)
                .frame(width: 8, height: 8)
                .padding(.top, 5)
            VStack(alignment: .leading, spacing: 2) {
                Text(row.name)
                    .font(.caption.bold())
                    .lineLimit(1)
                    .truncationMode(.middle)
                Text(row.statusText)
                    .font(.caption)
                    .foregroundStyle(row.tone == .error ? Color.red : Color.primary)
                    .lineLimit(2)
                if let progress = row.progress {
                    ProgressView(value: progress)
                        .progressViewStyle(.linear)
                        .controlSize(.mini)
                }
                if !row.detailText.isEmpty {
                    Text(row.detailText)
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }
}
