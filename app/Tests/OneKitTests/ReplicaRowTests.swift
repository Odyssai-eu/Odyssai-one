import Testing
import OneKit

private func replica(
    _ name: String = "mini-salon",
    status: String = "ok",
    phase: String = "idle",
    queue: Int? = nil,
    tps: Double? = nil,
    done: Int64? = nil,
    total: Int64? = nil,
    error: String? = nil
) -> ReplicaStatus {
    ReplicaStatus(name: name, status: status, queue: queue, tps: tps, phase: phase,
                  bytesDone: done, bytesTotal: total, error: error)
}

@Suite("Ligne de replica : mise en forme pure")
struct ReplicaRowTests {
    @Test("injoignable : « Injoignable », ton d'erreur, pas de barre")
    func unreachable() {
        let row = ReplicaRow(replica(status: "unreachable", phase: "ready", queue: 1, tps: 30))
        #expect(row.statusText == "Injoignable")
        #expect(row.tone == .error)
        #expect(row.progress == nil)
        #expect(row.detailText == "")
    }

    @Test("idle : en attente, ton idle")
    func idle() {
        let row = ReplicaRow(replica(phase: "idle"))
        #expect(row.statusText == "En attente")
        #expect(row.tone == .idle)
        #expect(row.progress == nil)
    }

    @Test("synchro à 50 % : pourcentage, barre à 0,5, détail en Go")
    func syncingHalf() {
        let row = ReplicaRow(replica(phase: "syncing", done: 1_200_000_000, total: 2_400_000_000))
        #expect(row.statusText == "Synchronisation 50 %")
        #expect(row.tone == .progress)
        #expect(row.progress == 0.5)
        #expect(row.detailText == "1,2 / 2,4 Go")
    }

    @Test("synchro à 0 % et à 100 %")
    func syncingBounds() {
        let start = ReplicaRow(replica(phase: "syncing", done: 0, total: 100))
        #expect(start.statusText == "Synchronisation 0 %")
        #expect(start.progress == 0)
        let end = ReplicaRow(replica(phase: "syncing", done: 100, total: 100))
        #expect(end.statusText == "Synchronisation 100 %")
        #expect(end.progress == 1)
    }

    @Test("synchro avec total nul : « Synchronisation… », pas de barre, pas de détail")
    func syncingZeroTotal() {
        let row = ReplicaRow(replica(phase: "syncing", done: 0, total: 0))
        #expect(row.statusText == "Synchronisation…")
        #expect(row.tone == .progress)
        #expect(row.progress == nil)
        #expect(row.detailText == "")
    }

    @Test("synchro sans octets connus : « Synchronisation… »")
    func syncingUnknownTotal() {
        let row = ReplicaRow(replica(phase: "syncing"))
        #expect(row.statusText == "Synchronisation…")
        #expect(row.progress == nil)
    }

    @Test("chargement : « Chargement… », ton progress, pas de barre")
    func loading() {
        let row = ReplicaRow(replica(phase: "loading"))
        #expect(row.statusText == "Chargement…")
        #expect(row.tone == .progress)
        #expect(row.progress == nil)
    }

    @Test("prêt avec file et débit : détail « File 2 · 31,5 tok/s »")
    func readyWithQueueAndSpeed() {
        let row = ReplicaRow(replica(phase: "ready", queue: 2, tps: 31.5))
        #expect(row.statusText == "Prêt")
        #expect(row.tone == .ok)
        #expect(row.progress == nil)
        #expect(row.detailText == "File 2 · 31,5 tok/s")
    }

    @Test("prêt sans débit : « File 2 » seul")
    func readyWithoutSpeed() {
        let row = ReplicaRow(replica(phase: "ready", queue: 2))
        #expect(row.detailText == "File 2")
    }

    @Test("prêt sans file : débit seul ; sans rien : détail vide")
    func readyPartial() {
        #expect(ReplicaRow(replica(phase: "ready", tps: 12)).detailText == "12,0 tok/s")
        #expect(ReplicaRow(replica(phase: "ready")).detailText == "")
    }

    @Test("erreurs : chaque code est traduit")
    func errorTranslations() {
        let cases: [(String, String)] = [
            ("model_too_large", "Erreur : modèle trop gros pour ce Mac"),
            ("model_not_shareable", "Erreur : modèle hors du dossier partagé du master"),
            ("unreachable", "Erreur : replica injoignable"),
            ("load_timeout", "Erreur : chargement trop long"),
            ("not_enough_disk", "Erreur : espace disque insuffisant"),
        ]
        for (code, text) in cases {
            let row = ReplicaRow(replica(phase: "error", error: code))
            #expect(row.statusText == text)
            #expect(row.tone == .error)
            #expect(row.progress == nil)
        }
    }

    @Test("erreur au texte libre : passe telle quelle")
    func errorFreeText() {
        let row = ReplicaRow(replica(phase: "error", error: "Disque plein sur le replica."))
        #expect(row.statusText == "Erreur : Disque plein sur le replica.")
    }

    @Test("erreur sans texte : « Erreur » seul")
    func errorWithoutText() {
        #expect(ReplicaRow(replica(phase: "error")).statusText == "Erreur")
        #expect(ReplicaRow(replica(phase: "error", error: "")).statusText == "Erreur")
    }

    @Test("phase inconnue : « État inconnu », ton idle")
    func unknownPhase() {
        let row = ReplicaRow(replica(phase: "rebooting"))
        #expect(row.statusText == "État inconnu")
        #expect(row.tone == .idle)
    }

    @Test("identifiant et nom : le nom du replica")
    func identity() {
        let row = ReplicaRow(replica("mac-atelier", phase: "idle"))
        #expect(row.id == "mac-atelier")
        #expect(row.name == "mac-atelier")
    }
}
