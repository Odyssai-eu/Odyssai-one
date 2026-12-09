import Foundation
import Testing
import OneKit

private let gibibyte: UInt64 = 1_073_741_824

private func state(
    server: String = "running",
    runner: String = "absent",
    mode: String = "normal",
    model: String? = nil,
    queue: Int = 0,
    tps: Double? = nil,
    error: String? = nil,
    endpoint: String? = nil
) -> ServerState {
    ServerState(
        mode: mode,
        server: server,
        runner: runner,
        model: model,
        queue: queue,
        tps: tps,
        error: error,
        endpoint: endpoint
    )
}

private func event(_ seq: Int) -> ActivityEvent {
    ActivityEvent(seq: seq, ts: Double(seq), kind: "request")
}

@Suite("Dashboard : santé et textes")
struct DashboardHealthTests {
    @Test("serveur injoignable")
    func unreachable() {
        let dashboard = Dashboard(state: nil, memory: nil)
        #expect(dashboard.health == .unreachable)
        #expect(dashboard.statusText == "Moteur injoignable")
        #expect(dashboard.symbolName == "exclamationmark.triangle")
    }

    @Test("service suspendu, même si le runner est prêt")
    func suspended() {
        let dashboard = Dashboard(state: state(server: "stopped", runner: "ready"), memory: nil)
        #expect(dashboard.health == .suspended)
        #expect(dashboard.statusText == "Service suspendu")
        #expect(dashboard.symbolName == "pause.circle")
    }

    @Test("correspondance runner -> santé, texte et symbole")
    func runnerMapping() {
        let cases: [(runner: String, health: EngineHealth, text: String, symbol: String)] = [
            ("absent", .noModel, "Aucun modèle", "circle.hexagongrid"),
            ("stopping", .noModel, "Aucun modèle", "circle.hexagongrid"),
            ("loading", .loading, "Chargement…", "arrow.triangle.2.circlepath"),
            ("ready", .ready, "Prêt", "circle.hexagongrid.fill"),
            ("busy", .busy, "En cours de génération", "bolt.fill"),
            ("error", .error, "Erreur", "xmark.octagon"),
            ("inconnu", .noModel, "Aucun modèle", "circle.hexagongrid"),
        ]
        for item in cases {
            let dashboard = Dashboard(state: state(runner: item.runner), memory: nil)
            #expect(dashboard.health == item.health, "runner \(item.runner)")
            #expect(dashboard.statusText == item.text, "runner \(item.runner)")
            #expect(dashboard.symbolName == item.symbol, "runner \(item.runner)")
        }
    }

    @Test("modes")
    func modes() {
        #expect(Dashboard(state: state(mode: "normal"), memory: nil).modeText == "Normal")
        #expect(Dashboard(state: state(mode: "replica"), memory: nil).modeText == "Replica")
        #expect(Dashboard(state: state(mode: "decision"), memory: nil).modeText == "Décision")
        #expect(Dashboard(state: nil, memory: nil).modeText == "—")
    }

    @Test("modèle présent et absent")
    func model() {
        #expect(Dashboard(state: state(model: "qwen3"), memory: nil).modelText == "qwen3")
        #expect(Dashboard(state: state(model: nil), memory: nil).modelText == "aucun modèle")
        #expect(Dashboard(state: state(model: ""), memory: nil).modelText == "aucun modèle")
    }

    @Test("file")
    func queue() {
        #expect(Dashboard(state: state(queue: 3), memory: nil).queueText == "File : 3")
        #expect(Dashboard(state: nil, memory: nil).queueText == "File : —")
    }

    @Test("file : valeur seule, pour la grille libellé-valeur")
    func queueValue() {
        #expect(Dashboard(state: state(queue: 0), memory: nil).queueValue == "0")
        #expect(Dashboard(state: state(queue: 3), memory: nil).queueValue == "3")
        #expect(Dashboard(state: nil, memory: nil).queueValue == "—")
    }

    @Test("débit : virgule française, tiret si absent")
    func tps() {
        #expect(Dashboard(state: state(tps: 31.5), memory: nil).tpsText == "31,5 tok/s")
        #expect(Dashboard(state: state(tps: nil), memory: nil).tpsText == "—")
    }

    @Test("RAM utilisée et totale, une décimale au plus")
    func memory() {
        let usedBytes = UInt64(18.2 * Double(gibibyte))
        let memory = MemoryUsage(usedBytes: usedBytes, totalBytes: 32 * gibibyte)
        #expect(Dashboard(state: nil, memory: memory).memoryText == "RAM 18,2 / 32 Go")
        #expect(Dashboard(state: nil, memory: nil).memoryText == "—")
    }

    @Test("RAM : valeur seule, pour la grille libellé-valeur")
    func memoryValue() {
        let memory = MemoryUsage(usedBytes: UInt64(18.2 * Double(gibibyte)), totalBytes: 32 * gibibyte)
        #expect(Dashboard(state: nil, memory: memory).memoryValue == "18,2 / 32 Go")
        #expect(Dashboard(state: nil, memory: nil).memoryValue == "—")
        #expect(Dashboard(state: nil, memory: MemoryUsage(usedBytes: 0, totalBytes: 0)).memoryValue == "—")
    }

    @Test("endpoint présent et absent")
    func endpoint() {
        #expect(Dashboard(state: state(endpoint: "http://127.0.0.1:8686/v1"), memory: nil).endpointText
            == "http://127.0.0.1:8686/v1")
        #expect(Dashboard(state: state(endpoint: nil), memory: nil).endpointText == "—")
    }

    @Test("erreur présente, absente, vide")
    func errorText() {
        #expect(Dashboard(state: state(error: "OOM"), memory: nil).errorText == "OOM")
        #expect(Dashboard(state: state(error: nil), memory: nil).errorText == nil)
        #expect(Dashboard(state: state(error: ""), memory: nil).errorText == nil)
    }
}

@Suite("ActivityLog")
struct ActivityLogTests {
    @Test("fusion sans doublon de seq, plus récent en premier")
    func mergedWithoutDuplicates() {
        let current = [event(1), event(2), event(3)]
        let merged = ActivityLog.merged(current, with: [event(3), event(4)])
        #expect(merged.map(\.seq) == [4, 3, 2, 1])
    }

    @Test("limite : garde les plus récents")
    func limit() {
        let fresh = (1...25).map(event)
        let merged = ActivityLog.merged([], with: fresh)
        #expect(merged.count == 20)
        #expect(merged.first?.seq == 25)
        #expect(merged.last?.seq == 6)
    }

    @Test("limite explicite")
    func explicitLimit() {
        let merged = ActivityLog.merged([], with: (1...5).map(event), limit: 2)
        #expect(merged.map(\.seq) == [5, 4])
    }

    @Test("listes vides")
    func emptyLists() {
        #expect(ActivityLog.merged([], with: []).isEmpty)
        #expect(ActivityLog.merged([event(1)], with: []).map(\.seq) == [1])
        #expect(ActivityLog.merged([], with: [event(2)]).map(\.seq) == [2])
    }

    @Test("lastSeq")
    func lastSeq() {
        #expect(ActivityLog.lastSeq([]) == 0)
        #expect(ActivityLog.lastSeq([event(5), event(2)]) == 5)
    }
}

@Suite("Dashboard : drafter")
struct DashboardDraftTests {
    @Test("DRAFT OK seulement quand le modele tourne avec son drafter")
    func draft() throws {
        let json = #"{"runner": "ready", "model": "m", "drafter": {"kind": "dflash"}}"#
        let decoded = try JSONDecoder().decode(ServerState.self, from: Data(json.utf8))
        #expect(decoded.drafterKind == "dflash")
        #expect(Dashboard(state: decoded, memory: nil).draftText == "DRAFT OK · dflash")

        let none = try JSONDecoder().decode(ServerState.self, from: Data(#"{"runner": "ready", "model": "m", "drafter": null}"#.utf8))
        #expect(none.drafterKind == nil)
        #expect(Dashboard(state: none, memory: nil).draftText == nil)

        var loading = decoded
        loading.runner = "loading"
        #expect(Dashboard(state: loading, memory: nil).draftText == nil)

        let again = try JSONDecoder().decode(ServerState.self, from: JSONEncoder().encode(decoded))
        #expect(again == decoded)
    }
}
