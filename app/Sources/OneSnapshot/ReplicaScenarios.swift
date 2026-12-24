import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures of the Cluster tab (in the dashboard): not in replica mode, master, unpaired and paired replica,
/// and the confirmation for switching to replica mode, rendered alone like the other sheets.
@MainActor
enum ReplicaScenarios {
    static let all: [Snapshot] = [
        DashboardScenarios.snapshot("dashboard-cluster-off", section: .cluster, dashboard: Dashboard(
            state: Scenario.state(),
            memory: Scenario.memory(used: 9.6, total: 32)
        )),
        cluster("dashboard-cluster-master", role: "master", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "master",
            cluster: "1a2b3c4d",
            rows: rows([ready, syncing, tooLarge, unreachable]),
            pairing: PairingCode(code: "12345678", expiresAt: Date().timeIntervalSince1970 + 605)
        )),
        cluster("dashboard-cluster-join", role: "replica", cluster: "", panel: ReplicaPanel(
            role: "replica",
            masters: [miniSalon, macBureau],
            lastError: "Pairing code rejected: it has expired or it has already been used.",
            draftCode: "12345678",
            selectedMaster: "mini-salon"
        )),
        cluster("dashboard-cluster-paired", role: "replica", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "replica",
            cluster: "1a2b3c4d",
            syncText: Copy.syncPercent(42)
        )),
        Snapshot(name: "replica-confirm", width: 360, view: AnyView(ReplicaConfirmView(onCancel: {}, onActivate: {}))),
    ]

    // MARK: - Sample peers and replicas

    private static let miniSalon = Peer(name: "mini-salon", host: "mini-salon.local", port: 8686,
                                        txt: ["role": "master", "version": "0.1.0", "model": "", "cluster": "1a2b3c4d"])
    private static let macBureau = Peer(name: "mac-bureau", host: "mac-bureau.local", port: 8686,
                                        txt: ["role": "master", "version": "0.1.0", "model": "", "cluster": "9f8e7d6c"])

    private static let ready = ReplicaStatus(
        name: "mini-salon", host: "mini-salon.local", port: 8686, status: "ok", runner: "ready",
        model: "mlx-community/Qwen3-4B-4bit", queue: 2, tps: 31.5, phase: "ready"
    )
    private static let syncing = ReplicaStatus(
        name: "mini-studio", host: "mini-studio.local", port: 8686, status: "ok", phase: "syncing",
        bytesDone: 1_200_000_000, bytesTotal: 2_400_000_000
    )
    private static let tooLarge = ReplicaStatus(
        name: "mac-studio-2", host: "mac-studio-2.local", port: 8686, status: "ok", phase: "error",
        error: "model_too_large"
    )
    private static let unreachable = ReplicaStatus(
        name: "mac-atelier", host: "mac-atelier.local", port: 8686, status: "unreachable", phase: "idle"
    )

    private static func rows(_ replicas: [ReplicaStatus]) -> [ReplicaRow] {
        replicas.map(ReplicaRow.init)
    }

    // MARK: - Tab

    /// The Cluster tab in replica mode, with the block as described by `panel`.
    private static func cluster(_ name: String, role: String, cluster: String, panel: ReplicaPanel) -> Snapshot {
        let state = ServerState(
            version: "1.0.0",
            mode: "replica",
            server: "running",
            runner: "absent",
            kind: "chat",
            restartRequired: panel.needsRestart,
            endpoint: "http://127.0.0.1:8686/v1",
            cluster: cluster,
            role: role
        )
        return DashboardScenarios.snapshot(name, section: .cluster, dashboard: Dashboard(
            state: state,
            memory: Scenario.memory(used: 9.6, total: 32)
        ), replica: panel)
    }
}
