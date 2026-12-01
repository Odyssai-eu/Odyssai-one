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

/// Espace fine insécable : séparateur de milliers français.
private let nbsp = "\u{202F}"

@Suite("Activité : décodage de /admin/state")
struct ActivityDecodingTests {
    @Test("bloc présent : tous les champs")
    func present() throws {
        let state = try decodeState("""
        {"runner": "busy", "activity": {"active": 3, "waiting": 2,
          "prefill": {"done": 1240, "total": 3000}, "decode_tokens": 412, "tps": 48.2}}
        """)
        #expect(state.activity == ServerState.Activity(
            active: 3, waiting: 2, prefill: .init(done: 1240, total: 3000), decodeTokens: 412, tps: 48.2
        ))
    }

    @Test("bloc absent : repos")
    func absent() throws {
        let state = try decodeState(#"{"runner": "ready"}"#)
        #expect(state.activity == .rest)
        #expect(state.activity.tps == nil)
    }

    @Test("bloc au repos tel que le serveur l'envoie")
    func rest() throws {
        let state = try decodeState("""
        {"activity": {"active": 0, "waiting": 0, "prefill": null, "decode_tokens": 0, "tps": null}}
        """)
        #expect(state.activity == .rest)
    }

    @Test("prefill absent ou null, et champs manquants : valeurs par défaut")
    func partial() throws {
        let state = try decodeState(#"{"activity": {"active": 1, "tps": 12.0}}"#)
        #expect(state.activity == ServerState.Activity(active: 1, waiting: 0, prefill: nil, decodeTokens: 0, tps: 12.0))
    }

    @Test("bloc d'une forme inconnue : repos, l'état reste lisible")
    func malformed() throws {
        let state = try decodeState(#"{"runner": "ready", "activity": "n'importe quoi"}"#)
        #expect(state.runner == "ready")
        #expect(state.activity == .rest)
    }
}

@Suite("Activité : textes du tableau de bord")
struct ActivityTextTests {
    @Test("au repos : rien de plus que le débit du dernier passage")
    func rest() {
        let board = dashboard(activity: .rest, tps: 31.5)
        #expect(!board.isRunning)
        #expect(board.prefillText == nil)
        #expect(board.generationText == nil)
        #expect(board.waitingText == nil)
        #expect(board.throughputText == "31,5 tok/s")
    }

    @Test("titre d'état au pluriel et au singulier, fr et en")
    func runningTitle() {
        let three = dashboard(activity: .init(active: 3))
        #expect(three.runningTitle == "En cours · 3 requêtes")
        #expect(Copy.$pinnedLanguage.withValue(.en) { three.runningTitle } == "Running · 3 requests")
        let one = dashboard(activity: .init(active: 1))
        #expect(one.runningTitle == "En cours · 1 requête")
        #expect(Copy.$pinnedLanguage.withValue(.en) { one.runningTitle } == "Running · 1 request")
    }

    @Test("préremplissage groupé, fr et en")
    func prefill() {
        let board = dashboard(activity: .init(active: 1, prefill: .init(done: 1240, total: 3000)))
        #expect(board.prefillText == "1\(nbsp)240 / 3\(nbsp)000 jetons")
        #expect(Copy.$pinnedLanguage.withValue(.en) { board.prefillText } == "1,240 / 3,000 tokens")
    }

    @Test("préremplissage sans avancement connu : la taille du prompt seule")
    func prefillSansAvancement() {
        let board = dashboard(activity: .init(active: 1, prefill: .init(done: 0, total: 3000)))
        #expect(board.prefillText == "3\(nbsp)000 jetons")
        #expect(Copy.$pinnedLanguage.withValue(.en) { board.prefillText } == "3,000 tokens")
    }

    @Test("préremplissage nul ou inconnu : pas de ligne")
    func prefillAbsent() {
        #expect(dashboard(activity: .init(active: 1, prefill: .init(done: 0, total: 0))).prefillText == nil)
    }

    @Test("génération avec débit instantané, singulier, sans débit connu")
    func generation() {
        let board = dashboard(activity: .init(active: 1, decodeTokens: 412, tps: 48.2))
        #expect(board.generationText == "412 jetons · 48,2 tok/s")
        #expect(Copy.$pinnedLanguage.withValue(.en) { board.generationText } == "412 tokens · 48.2 tok/s")
        #expect(dashboard(activity: .init(active: 1, decodeTokens: 1)).generationText == "1 jeton")
        #expect(dashboard(activity: .init(active: 1, decodeTokens: 0, tps: 9)).generationText == nil)
    }

    @Test("file : affichée seulement quand elle n'est pas vide")
    func waiting() {
        #expect(dashboard(activity: .init(active: 1, waiting: 2)).waitingText == "2")
        #expect(dashboard(activity: .init(active: 1, waiting: 0)).waitingText == nil)
    }

    @Test("débit de la tuile : instantané pendant une génération, le dernier débit sinon")
    func throughput() {
        let generating = dashboard(activity: .init(active: 1, decodeTokens: 40, tps: 48.2), tps: 31.5)
        #expect(generating.throughputText == "48,2 tok/s")
        let prefilling = dashboard(activity: .init(active: 1, prefill: .init(done: 1, total: 2), tps: 0), tps: 31.5)
        #expect(prefilling.throughputText == "31,5 tok/s")
    }

    @Test("grappe : somme des files des cibles, absente hors master")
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

    @Test("groupement des milliers")
    func grouping() {
        #expect(NumberText.grouped(0) == "0")
        #expect(NumberText.grouped(999) == "999")
        #expect(NumberText.grouped(1000) == "1\(nbsp)000")
        #expect(NumberText.grouped(3_000_000) == "3\(nbsp)000\(nbsp)000")
        #expect(NumberText.grouped(-1240) == "-1\(nbsp)240")
    }
}
