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

@Suite("ModelList: presentation, filter, sort")
struct ModelListTests {
    @Test("one row per model in the folder, named by its id, installed")
    func oneRowPerLocalModel() throws {
        let result = rows(local: [local("a/qwen")])
        #expect(result.map(\.id) == ["a/qwen"])
        #expect(try row("a/qwen", in: result).status == .installed)
    }

    @Test("no model in the folder: no rows")
    func emptyFolder() {
        #expect(rows(local: []).isEmpty)
        #expect(rows(local: [], loaded: "absent").isEmpty)
    }

    @Test("loaded status: it is the current model; a model loaded outside the folder does not appear")
    func loadedStatus() throws {
        let result = rows(local: [local("a"), local("b")], loaded: "a")
        #expect(try row("a", in: result).status == .loaded)
        #expect(try row("b", in: result).status == .installed)
        #expect(rows(local: [local("a")], loaded: "elsewhere").map(\.status) == [.installed])
    }

    @Test("the loaded model goes first, even if it comes later by name")
    func loadedFirst() {
        let result = rows(local: [local("zzz"), local("aaa")], loaded: "zzz")
        #expect(result.map(\.id) == ["zzz", "aaa"])
    }

    @Test("order: loaded first, then by id ignoring case")
    func fullOrder() {
        let result = rows(
            local: [local("bravo"), local("Alpha"), local("loaded-id"), local("delta"), local("Charlie")],
            loaded: "loaded-id"
        )
        #expect(result.map(\.id) == [
            "loaded-id",   // loaded
            "Alpha",
            "bravo",
            "Charlie",
            "delta",
        ])
    }

    @Test("search: case- and accent-insensitive substring on the id")
    func search() {
        let models = [local("org/Qwén-4B"), local("org/llama")]
        #expect(rows(local: models, search: "QWEN").map(\.id) == ["org/Qwén-4B"])
        #expect(rows(local: models, search: "qwén").map(\.id) == ["org/Qwén-4B"])
        #expect(rows(local: models, search: "llama").map(\.id) == ["org/llama"])
        #expect(rows(local: models, search: "").count == 2)
        #expect(rows(local: models, search: "   ").count == 2)
        #expect(rows(local: models, search: "absent").isEmpty)
    }

    @Test("needsCodeApproval: unapproved custom code only")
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

    @Test("size: the folder's; '—' if missing")
    func sizeText() throws {
        let result = rows(local: [local("a", size: 2_400_000_000), local("b", size: nil)])
        #expect(try row("a", in: result).sizeText == "2,4 Go")
        #expect(try row("b", in: result).sizeText == "—")
    }

    @Test("detail: model and bits, missing parts omitted")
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

@Suite("ModelList: size formats")
struct ModelListSizeTests {
    @Test("sizeText: missing, zero, negative, MB, GB")
    func sizeText() {
        #expect(ModelList.sizeText(nil) == "—")
        #expect(ModelList.sizeText(0) == "—")
        #expect(ModelList.sizeText(-5) == "—")
        #expect(ModelList.sizeText(349_711_765) == "350 Mo")
        #expect(ModelList.sizeText(2_400_000_000) == "2,4 Go")
        #expect(ModelList.sizeText(64_000_000_000) == "64,0 Go")
    }

    @Test("ramText: gibibytes, like the dashboard")
    func ramText() {
        #expect(ModelList.ramText(34_359_738_368) == "32,0 Go")
        #expect(ModelList.ramText(nil) == "—")
    }
}
