import Foundation
import Testing
@testable import OneKit

private func decodeState(_ json: String) throws -> ServerState {
    try JSONDecoder().decode(ServerState.self, from: Data(json.utf8))
}

private func dashboard(
    activity: ServerState.Activity,
    tps: Double? = 31.5,
    targets: [ServerState.Target] = []
) -> Dashboard {
    Dashboard(
        state: ServerState(runner: "busy", model: "qwen", tps: tps, targets: targets, activity: activity),
        memory: nil
    )
}

/// Narrow no-break space: French thousands separator.
private let nbsp = "\u{202F}"

@Suite("Activity: decoding /admin/state")
struct ActivityDecodingTests {
    @Test("block present: all fields")
    func present() throws {
        let state = try decodeState("""
        {"runner": "busy", "activity": {"active": 3, "waiting": 2,
          "prefill": {"done": 1240, "total": 3000}, "decode_tokens": 412, "tps": 48.2}}
        """)
        #expect(state.activity == ServerState.Activity(
            active: 3, waiting: 2, prefill: .init(done: 1240, total: 3000), decodeTokens: 412, tps: 48.2
        ))
    }

    @Test("block absent: idle")
    func absent() throws {
        let state = try decodeState(#"{"runner": "ready"}"#)
        #expect(state.activity == .rest)
        #expect(state.activity.tps == nil)
    }

    @Test("idle block as sent by the server")
    func rest() throws {
        let state = try decodeState("""
        {"activity": {"active": 0, "waiting": 0, "prefill": null, "decode_tokens": 0, "tps": null}}
        """)
        #expect(state.activity == .rest)
    }

    @Test("prefill absent or null, and missing fields: default values")
    func partial() throws {
        let state = try decodeState(#"{"activity": {"active": 1, "tps": 12.0}}"#)
        #expect(state.activity == ServerState.Activity(active: 1, waiting: 0, prefill: nil, decodeTokens: 0, tps: 12.0))
    }

    @Test("block of unknown shape: idle, state stays readable")
    func malformed() throws {
        let state = try decodeState(#"{"runner": "ready", "activity": "n'importe quoi"}"#)
        #expect(state.runner == "ready")
        #expect(state.activity == .rest)
    }
}

@Suite("Activity: dashboard texts")
struct ActivityTextTests {
    @Test("idle: nothing beyond the throughput of the last pass")
    func rest() {
        let board = dashboard(activity: .rest, tps: 31.5)
        #expect(!board.isRunning)
        #expect(board.prefillText == nil)
        #expect(board.generationText == nil)
        #expect(board.waitingText == nil)
        #expect(board.throughputText == "31,5 tok/s")
    }

    @Test("status title plural and singular, fr and en")
    func runningTitle() {
        let three = dashboard(activity: .init(active: 3))
        #expect(three.runningTitle == "En cours · 3 requêtes")
        #expect(Copy.$pinnedLanguage.withValue(.en) { three.runningTitle } == "Running · 3 requests")
        let one = dashboard(activity: .init(active: 1))
        #expect(one.runningTitle == "En cours · 1 requête")
        #expect(Copy.$pinnedLanguage.withValue(.en) { one.runningTitle } == "Running · 1 request")
    }

    @Test("batched prefill, fr and en")
    func prefill() {
        let board = dashboard(activity: .init(active: 1, prefill: .init(done: 1240, total: 3000)))
        #expect(board.prefillText == "1\(nbsp)240 / 3\(nbsp)000 jetons")
        #expect(Copy.$pinnedLanguage.withValue(.en) { board.prefillText } == "1,240 / 3,000 tokens")
    }

    @Test("prefill with no known progress: prompt size only")
    func prefillSansAvancement() {
        let board = dashboard(activity: .init(active: 1, prefill: .init(done: 0, total: 3000)))
        #expect(board.prefillText == "3\(nbsp)000 jetons")
        #expect(Copy.$pinnedLanguage.withValue(.en) { board.prefillText } == "3,000 tokens")
    }

    @Test("null or unknown prefill: no line")
    func prefillAbsent() {
        #expect(dashboard(activity: .init(active: 1, prefill: .init(done: 0, total: 0))).prefillText == nil)
    }

    @Test("generation with instantaneous throughput, singular, without known throughput")
    func generation() {
        let board = dashboard(activity: .init(active: 1, decodeTokens: 412, tps: 48.2))
        #expect(board.generationText == "412 jetons · 48,2 tok/s")
        #expect(Copy.$pinnedLanguage.withValue(.en) { board.generationText } == "412 tokens · 48.2 tok/s")
        #expect(dashboard(activity: .init(active: 1, decodeTokens: 1)).generationText == "1 jeton")
        #expect(dashboard(activity: .init(active: 1, decodeTokens: 0, tps: 9)).generationText == nil)
    }

    @Test("queue: shown only when it is not empty")
    func waiting() {
        #expect(dashboard(activity: .init(active: 1, waiting: 2)).waitingText == "2")
        #expect(dashboard(activity: .init(active: 1, waiting: 0)).waitingText == nil)
    }

    @Test("tile throughput: instantaneous during a generation, the last throughput otherwise")
    func throughput() {
        let generating = dashboard(activity: .init(active: 1, decodeTokens: 40, tps: 48.2), tps: 31.5)
        #expect(generating.throughputText == "48,2 tok/s")
        let prefilling = dashboard(activity: .init(active: 1, prefill: .init(done: 1, total: 2), tps: 0), tps: 31.5)
        #expect(prefilling.throughputText == "31,5 tok/s")
    }

    @Test("cluster: sum of target queues, absent outside master")
    func cluster() {
        let master = dashboard(activity: .rest, targets: [
            ServerState.Target(name: "local", queue: 2),
            ServerState.Target(name: "ultra-256a", queue: 1),
        ])
        #expect(master.clusterRequestsText == "3 requêtes dans la grappe")
        #expect(Copy.$pinnedLanguage.withValue(.en) { master.clusterRequestsText } == "3 requests in the cluster")
        let single = dashboard(activity: .rest, targets: [ServerState.Target(name: "local", queue: 1)])
        #expect(single.clusterRequestsText == "1 requête dans la grappe")
        #expect(dashboard(activity: .rest).clusterRequestsText == nil)
    }

    @Test("thousands grouping")
    func grouping() {
        #expect(NumberText.grouped(0) == "0")
        #expect(NumberText.grouped(999) == "999")
        #expect(NumberText.grouped(1000) == "1\(nbsp)000")
        #expect(NumberText.grouped(3_000_000) == "3\(nbsp)000\(nbsp)000")
        #expect(NumberText.grouped(-1240) == "-1\(nbsp)240")
    }
}
