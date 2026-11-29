import Foundation
import Testing
import OneKit

private func local(_ id: String, size: Int64? = 1_000_000_000, type: String? = "qwen3", bits: Int? = 4,
                   custom: Bool = false, trusted: Bool = true) -> LocalModel {
    LocalModel(
        id: id,
        path: "/m/\(id)",
        sizeBytes: size,
        modelType: type,
        quantization: bits.map { Quantization(bits: $0, groupSize: 64) },
        customCode: custom,
        trusted: trusted
    )
}

private func rows(local: [LocalModel] = [], loaded: String? = nil, search: String = "") -> [ModelRow] {
    ModelList.rows(local: local, loadedModel: loaded, search: search)
}

private func row(_ id: String, in result: [ModelRow]) throws -> ModelRow {
    try #require(result.first { $0.id == id })
}

@Suite("ModelList : présentation, filtre, tri")
struct ModelListTests {
    @Test("une ligne par modèle du dossier, nommée par son id, installée")
    func oneRowPerLocalModel() throws {
        let result = rows(local: [local("a/qwen")])
        #expect(result.map(\.id) == ["a/qwen"])
        #expect(try row("a/qwen", in: result).status == .installed)
    }

    @Test("aucun modèle dans le dossier : aucune ligne")
    func emptyFolder() {
        #expect(rows(local: []).isEmpty)
        #expect(rows(local: [], loaded: "absent").isEmpty)
    }

    @Test("statut chargé : c'est le modèle courant ; un modèle chargé hors du dossier n'apparaît pas")
    func loadedStatus() throws {
        let result = rows(local: [local("a"), local("b")], loaded: "a")
        #expect(try row("a", in: result).status == .loaded)
        #expect(try row("b", in: result).status == .installed)
        #expect(rows(local: [local("a")], loaded: "elsewhere").map(\.status) == [.installed])
    }

    @Test("le modèle chargé passe en tête, même s'il vient après par le nom")
    func loadedFirst() {
        let result = rows(local: [local("zzz"), local("aaa")], loaded: "zzz")
        #expect(result.map(\.id) == ["zzz", "aaa"])
    }

    @Test("ordre : chargé d'abord, puis par id sans tenir compte de la casse")
    func fullOrder() {
        let result = rows(
            local: [local("bravo"), local("Alpha"), local("loaded-id"), local("delta"), local("Charlie")],
            loaded: "loaded-id"
        )
        #expect(result.map(\.id) == [
            "loaded-id",   // chargé
            "Alpha",
            "bravo",
            "Charlie",
            "delta",
        ])
    }

    @Test("recherche : sous-chaîne sans tenir compte de la casse, ni des accents, sur l'id")
    func search() {
        let models = [local("org/Qwén-4B"), local("org/llama")]
        #expect(rows(local: models, search: "QWEN").map(\.id) == ["org/Qwén-4B"])
        #expect(rows(local: models, search: "qwén").map(\.id) == ["org/Qwén-4B"])
        #expect(rows(local: models, search: "llama").map(\.id) == ["org/llama"])
        #expect(rows(local: models, search: "").count == 2)
        #expect(rows(local: models, search: "   ").count == 2)
        #expect(rows(local: models, search: "absent").isEmpty)
    }

    @Test("needsCodeApproval : code personnalisé non approuvé seulement")
    func codeApproval() throws {
        let result = rows(local: [
            local("custom-untrusted", custom: true, trusted: false),
            local("custom-trusted", custom: true, trusted: true),
            local("plain", custom: false, trusted: false),
        ])
        #expect(try row("custom-untrusted", in: result).needsCodeApproval)
        #expect(try row("custom-trusted", in: result).needsCodeApproval == false)
        #expect(try row("plain", in: result).needsCodeApproval == false)
    }

    @Test("taille : celle du dossier ; « — » si absente")
    func sizeText() throws {
        let result = rows(local: [local("a", size: 2_400_000_000), local("b", size: nil)])
        #expect(try row("a", in: result).sizeText == "2,4 Go")
        #expect(try row("b", in: result).sizeText == "—")
    }

    @Test("détail : modèle et bits, parties absentes omises")
    func detailText() throws {
        let result = rows(local: [
            local("full", type: "qwen3", bits: 4),
            local("bits-only", type: nil, bits: 8),
            local("none", type: nil, bits: nil),
        ])
        #expect(try row("full", in: result).detailText == "qwen3 · 4 bits")
        #expect(try row("bits-only", in: result).detailText == "8 bits")
        #expect(try row("none", in: result).detailText == "")
    }
}

@Suite("ModelList : formats de taille")
struct ModelListSizeTests {
    @Test("sizeText : absent, nul, négatif, Mo, Go")
    func sizeText() {
        #expect(ModelList.sizeText(nil) == "—")
        #expect(ModelList.sizeText(0) == "—")
        #expect(ModelList.sizeText(-5) == "—")
        #expect(ModelList.sizeText(349_711_765) == "350 Mo")
        #expect(ModelList.sizeText(2_400_000_000) == "2,4 Go")
        #expect(ModelList.sizeText(64_000_000_000) == "64,0 Go")
    }

    @Test("ramText : gibioctets, comme le tableau de bord")
    func ramText() {
        #expect(ModelList.ramText(34_359_738_368) == "32,0 Go")
        #expect(ModelList.ramText(nil) == "—")
    }
}
