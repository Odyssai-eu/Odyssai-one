import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures de la grappe : le menu en mode replica (master, replica non appairé, appairé, erreurs) et la
/// confirmation de passage en mode replica, rendus comme les autres (clair puis sombre).
@MainActor
enum ReplicaScenarios {
    static let all: [Snapshot] = [
        menu("replica-master-empty", role: "master", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "master", cluster: "1a2b3c4d"
        )),
        menu("replica-master-code", role: "master", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "master",
            cluster: "1a2b3c4d",
            rows: rows([ready, syncing, tooLarge]),
            pairing: PairingCode(code: "12345678", expiresAt: Date().timeIntervalSince1970 + 605)
        )),
        menu("replica-master-many", role: "master", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "master",
            cluster: "1a2b3c4d",
            rows: rows(manyReplicas),
            pairing: PairingCode(code: "12345678", expiresAt: Date().timeIntervalSince1970 + 605)
        )),
        menu("replica-master-unreachable", role: "master", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "master",
            cluster: "1a2b3c4d",
            rows: rows([unreachable, ready])
        )),
        menu("replica-join", role: "replica", cluster: "", panel: ReplicaPanel(
            role: "replica",
            masters: [miniSalon, macBureau],
            draftCode: "1234 5678",
            selectedMaster: "mini-salon"
        )),
        menu("replica-join-empty", role: "replica", cluster: "", panel: ReplicaPanel(
            role: "replica"
        )),
        menu("replica-paired", role: "replica", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "replica",
            cluster: "1a2b3c4d",
            syncText: "Synchronisation 42 %"
        )),
        menu("replica-needs-restart", role: "master", cluster: "1a2b3c4d", panel: ReplicaPanel(
            role: "master",
            cluster: "1a2b3c4d",
            rows: rows([ready]),
            needsRestart: true
        )),
        menu("replica-error", role: "replica", cluster: "", panel: ReplicaPanel(
            role: "replica",
            masters: [miniSalon],
            lastError: "Code d'appairage refusé : il a expiré ou il a déjà été utilisé.",
            draftCode: "12345678",
            selectedMaster: "mini-salon"
        )),
        Snapshot(name: "replica-confirm", width: 360, view: AnyView(ReplicaConfirmView(onCancel: {}, onActivate: {}))),
    ]

    // MARK: - Pairs et replicas d'exemple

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

    /// Douze replicas : le menu dépasse 640 points et le contenu au-dessus de « Quitter » défile.
    private static let manyReplicas: [ReplicaStatus] = (1...12).map { index in
        ReplicaStatus(name: "replica-\(index)", host: "replica-\(index).local", port: 8686, status: "ok",
                      runner: "ready", model: "mlx-community/Qwen3-4B-4bit", queue: index % 3, tps: 30.0 + Double(index),
                      phase: "ready")
    }

    private static func rows(_ replicas: [ReplicaStatus]) -> [ReplicaRow] {
        replicas.map(ReplicaRow.init)
    }

    // MARK: - Menu

    /// Le menu en mode replica, avec le bloc « Grappe » tel que `panel` le décrit.
    private static func menu(_ name: String, role: String, cluster: String, panel: ReplicaPanel) -> Snapshot {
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
        let dashboard = Dashboard(state: state, memory: MemoryUsage(
            usedBytes: UInt64(9.6 * Scenario.gib),
            totalBytes: UInt64(32 * Scenario.gib)
        ))
        return Snapshot(name: name, width: 320, view: AnyView(MenuView(
            engine: .running,
            dashboard: dashboard,
            events: [],
            version: "0.1.0 (1)",
            commandError: nil,
            busy: false,
            replica: panel,
            onCommand: { _ in },
            onMode: { _ in },
            onModels: {},
            onRestart: {},
            onQuit: {},
            settings: SettingsPanel(launchAtLogin: .unavailable, needsRestart: panel.needsRestart)
        )))
    }
}
