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

private func entry(_ id: String, name: String? = nil, modes: [String] = ["normal"], size: Int64? = 1_000_000_000,
                   minRAM: Double? = 8, fits: Bool = true, family: String? = nil) -> CatalogModel {
    CatalogModel(id: id, name: name, family: family, sizeBytes: size, minRamGB: minRAM, modes: modes,
                 installed: false, fits: fits)
}

private func download(_ id: String, _ state: String, done: Int64 = 0, total: Int64 = 100,
                      error: String? = nil) -> DownloadStatus {
    DownloadStatus(id: id, state: state, bytesDone: done, bytesTotal: total, error: error)
}

private func rows(local: [LocalModel] = [], catalog: [CatalogModel] = [], downloads: [DownloadStatus] = [],
                  mode: String = "normal", loaded: String? = nil, search: String = "") -> [ModelRow] {
    ModelList.rows(local: local, catalog: catalog, downloads: downloads, mode: mode,
                   loadedModel: loaded, search: search)
}

private func row(_ id: String, in result: [ModelRow]) throws -> ModelRow {
    try #require(result.first { $0.id == id })
}

@Suite("ModelList : fusion, filtres, statuts, tri")
struct ModelListTests {
    @Test("un modèle local et au catalogue : une seule ligne, nom du catalogue, statut local")
    func mergesLocalAndCatalog() throws {
        let result = rows(local: [local("a/qwen")], catalog: [entry("a/qwen", name: "Qwen Alpha")])
        #expect(result.count == 1)
        #expect(result[0].name == "Qwen Alpha")
        #expect(result[0].status == .installed)
    }

    @Test("filtre par mode : entrée du catalogue seulement si son mode correspond ; local toujours visible")
    func filtersCatalogByMode() {
        let result = rows(
            local: [local("only/local")],
            catalog: [entry("normal/only", modes: ["normal"]), entry("decision/only", modes: ["decision"])],
            mode: "decision"
        )
        #expect(result.map(\.id).sorted() == ["decision/only", "only/local"])
    }

    @Test("statut chargé : c'est le modèle courant")
    func loadedStatus() throws {
        let result = rows(local: [local("a")], catalog: [entry("a")], loaded: "a")
        #expect(try row("a", in: result).status == .loaded)
    }

    @Test("statuts : installé, téléchargeable, trop gros")
    func installedDownloadableTooLarge() throws {
        let result = rows(
            local: [local("i")],
            catalog: [entry("d"), entry("t", minRAM: 48, fits: false)]
        )
        #expect(try row("i", in: result).status == .installed)
        #expect(try row("d", in: result).status == .downloadable)
        #expect(try row("t", in: result).status == .tooLarge(requiredGB: 48))
    }

    @Test("téléchargement en cours : fraction et « 42 % » ; vérification : « Vérification… »")
    func downloadingStates() throws {
        let result = rows(
            catalog: [entry("run"), entry("check")],
            downloads: [
                download("run", "running", done: 42, total: 100),
                download("check", "verifying", done: 0, total: 100),
            ]
        )
        #expect(try row("run", in: result).status == .downloading(fraction: 0.42, stateText: "42 %"))
        #expect(try row("check", in: result).status == .downloading(fraction: 0, stateText: "Vérification…"))
    }

    @Test("téléchargement en cours l'emporte sur téléchargeable")
    func downloadWinsOverDownloadable() throws {
        let result = rows(catalog: [entry("a")], downloads: [download("a", "running", done: 1, total: 4)])
        #expect(try row("a", in: result).status == .downloading(fraction: 0.25, stateText: "25 %"))
    }

    @Test("octets totaux nuls : fraction 0, pas de division par zéro")
    func zeroTotal() throws {
        let result = rows(catalog: [entry("a")], downloads: [download("a", "running", done: 5, total: 0)])
        #expect(try row("a", in: result).status == .downloading(fraction: 0, stateText: "0 %"))
    }

    @Test("téléchargement en erreur : failed avec le message")
    func failedStatus() throws {
        let result = rows(catalog: [entry("a")], downloads: [download("a", "error", error: "connexion perdue")])
        #expect(try row("a", in: result).status == .failed("connexion perdue"))
    }

    @Test("done et cancelled sont ignorés : le statut vient de la liste locale ou du catalogue")
    func finishedDownloadsIgnored() throws {
        let result = rows(
            catalog: [entry("done"), entry("cancelled")],
            downloads: [download("done", "done", done: 100, total: 100), download("cancelled", "cancelled")]
        )
        #expect(try row("done", in: result).status == .downloadable)
        #expect(try row("cancelled", in: result).status == .downloadable)
    }

    @Test("le modèle chargé passe en tête, même s'il vient après par le nom")
    func loadedFirst() {
        let result = rows(local: [local("zzz"), local("aaa")], loaded: "zzz")
        #expect(result.map(\.id) == ["zzz", "aaa"])
    }

    @Test("ordre complet : chargé, installés, en téléchargement, téléchargeables et échecs, trop gros ; nom sans casse")
    func fullOrder() {
        let result = rows(
            local: [local("loaded-id"), local("bravo"), local("Alpha")],
            catalog: [
                entry("too-big", name: "Zeta", minRAM: 64, fits: false),
                entry("dl", name: "beta-dl"),
                entry("failing", name: "Gamma"),
                entry("ready", name: "delta"),
                entry("ing", name: "Epsilon"),
            ],
            downloads: [
                download("ing", "running", done: 1, total: 2),
                download("failing", "error", error: "x"),
            ],
            loaded: "loaded-id"
        )
        #expect(result.map(\.id) == [
            "loaded-id",   // chargé
            "Alpha",       // installés, par nom sans casse
            "bravo",
            "ing",         // en téléchargement
            "dl",          // téléchargeables et échecs, par nom
            "ready",       // nom « delta »
            "failing",     // nom « Gamma »
            "too-big",     // trop gros
        ])
    }

    @Test("recherche : sous-chaîne sans tenir compte de la casse, ni des accents, sur l'id et le nom")
    func search() {
        let catalog = [entry("org/Qwén-4B", name: "Qwén 4B"), entry("org/llama", name: "Llama")]
        #expect(rows(catalog: catalog, search: "QWEN").map(\.id) == ["org/Qwén-4B"])
        #expect(rows(catalog: catalog, search: "qwén").map(\.id) == ["org/Qwén-4B"])
        #expect(rows(catalog: catalog, search: "llama").map(\.id) == ["org/llama"])
        #expect(rows(catalog: catalog, search: "").count == 2)
        #expect(rows(catalog: catalog, search: "   ").count == 2)
        #expect(rows(catalog: catalog, search: "absent").isEmpty)
    }

    @Test("needsCodeApproval : installé, code personnalisé, non approuvé")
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

    @Test("taille : locale d'abord, sinon celle du catalogue")
    func sizeSource() throws {
        let result = rows(local: [local("a", size: 2_400_000_000)], catalog: [entry("a", size: 1_000_000_000), entry("b", size: 64_000_000_000)])
        #expect(try row("a", in: result).sizeText == "2,4 Go")
        #expect(try row("b", in: result).sizeText == "64,0 Go")
    }

    @Test("détail : modèle et bits, parties absentes omises, famille du catalogue en repli")
    func detailText() throws {
        let result = rows(
            local: [local("full", type: "qwen3", bits: 4), local("bits-only", type: nil, bits: 8), local("none", type: nil, bits: nil)],
            catalog: [entry("fam", family: "llama")]
        )
        #expect(try row("full", in: result).detailText == "qwen3 · 4 bits")
        #expect(try row("bits-only", in: result).detailText == "8 bits")
        #expect(try row("none", in: result).detailText == "")
        #expect(try row("fam", in: result).detailText == "llama")
    }

    @Test("nom : id à défaut de nom au catalogue")
    func nameFallback() throws {
        let result = rows(catalog: [entry("org/no-name")])
        #expect(try row("org/no-name", in: result).name == "org/no-name")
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

    @Test("gigabytesText : entier sans décimale, sinon une décimale")
    func gigabytesText() {
        #expect(ModelList.gigabytesText(48) == "48 Go")
        #expect(ModelList.gigabytesText(7.5) == "7,5 Go")
    }

    @Test("ramText : gibioctets, comme le tableau de bord")
    func ramText() {
        #expect(ModelList.ramText(34_359_738_368) == "32,0 Go")
        #expect(ModelList.ramText(nil) == "—")
    }
}
