import Foundation
import Testing
@testable import OneKit

private func decodeState(_ json: String) throws -> ServerState {
    try JSONDecoder().decode(ServerState.self, from: Data(json.utf8))
}

private let embedder = "anfedoro/bge-m3-mlx-fp16"

private func board(_ embeddings: ServerState.Embeddings?) -> Dashboard {
    Dashboard(
        state: ServerState(runner: "ready", model: "qwen", embeddings: embeddings),
        memory: nil
    )
}

@Suite("Embeddings : décodage du bloc de /admin/state")
struct EmbeddingsDecodingTests {
    @Test("bloc présent : tous les champs")
    func present() throws {
        let state = try decodeState("""
        {"runner": "ready", "embeddings": {"model": "\(embedder)", "state": "ready", "error": null, "active": 2}}
        """)
        #expect(state.embeddings == ServerState.Embeddings(model: embedder, state: "ready", error: nil, active: 2))
    }

    @Test("bloc absent : pas d'embeddings")
    func absent() throws {
        #expect(try decodeState(#"{"runner": "ready"}"#).embeddings == nil)
    }

    @Test("bloc null : pas d'embeddings")
    func null() throws {
        #expect(try decodeState(#"{"runner": "ready", "embeddings": null}"#).embeddings == nil)
    }

    @Test("champs manquants : valeurs par défaut, le reste est lu")
    func partial() throws {
        let state = try decodeState(#"{"embeddings": {"model": "\#(embedder)"}}"#)
        #expect(state.embeddings == ServerState.Embeddings(model: embedder, state: "absent", error: nil, active: 0))
    }

    @Test("erreur de chargement : message lu, modèle nul")
    func failed() throws {
        let state = try decodeState(#"{"embeddings": {"model": null, "state": "error", "error": "pooling absent", "active": 0}}"#)
        #expect(state.embeddings?.state == "error")
        #expect(state.embeddings?.error == "pooling absent")
        #expect(state.embeddings?.loadedModel == nil)
    }

    @Test("bloc d'une forme inconnue : absent, l'état reste lisible")
    func malformed() throws {
        let state = try decodeState(#"{"runner": "ready", "embeddings": "n'importe quoi"}"#)
        #expect(state.runner == "ready")
        #expect(state.embeddings == nil)
    }

    @Test("loadedModel : nil pendant le chargement et en erreur, le modèle sinon")
    func loadedModel() {
        #expect(ServerState.Embeddings(model: embedder, state: "loading").loadedModel == nil)
        #expect(ServerState.Embeddings(model: embedder, state: "error").loadedModel == nil)
        #expect(ServerState.Embeddings(model: embedder, state: "ready").loadedModel == embedder)
        #expect(ServerState.Embeddings(model: embedder, state: "busy").loadedModel == embedder)
    }
}

@Suite("Embeddings : genre des modèles locaux")
struct LocalModelKindTests {
    @Test("kind lu quand il est là, nil sinon et pour null")
    func kind() throws {
        let emb = try JSONDecoder().decode(LocalModel.self, from: Data(#"{"id": "a", "kind": "embeddings"}"#.utf8))
        #expect(emb.kind == "embeddings")
        let chat = try JSONDecoder().decode(LocalModel.self, from: Data(#"{"id": "b"}"#.utf8))
        #expect(chat.kind == nil)
        let nulled = try JSONDecoder().decode(LocalModel.self, from: Data(#"{"id": "c", "kind": null}"#.utf8))
        #expect(nulled.kind == nil)
    }
}

@Suite("Embeddings : textes du tableau de bord")
struct EmbeddingsDashboardTests {
    private let readyEmbedder = ServerState.Embeddings(model: embedder, state: "ready", error: nil, active: 2)

    @Test("sans bloc : rien à afficher, pas de déchargement")
    func absent() {
        let dashboard = board(nil)
        #expect(dashboard.embeddings == nil)
        #expect(dashboard.embeddingsSummaryText == nil)
        #expect(!dashboard.canUnloadEmbeddings)
    }

    @Test("prêt : nom, état, requêtes, résumé, déchargement permis, fr et en")
    func ready() {
        let dashboard = board(readyEmbedder)
        #expect(dashboard.embeddingsName == embedder)
        #expect(dashboard.embeddingsStateText == "Prêt")
        #expect(dashboard.embeddingsRunningText == "2")
        #expect(dashboard.embeddingsErrorText == nil)
        #expect(dashboard.embeddingsSummaryText == "\(embedder) · Prêt")
        #expect(dashboard.canUnloadEmbeddings)
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.embeddingsStateText } == "Ready")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.embeddingsSummaryText } == "\(embedder) · Ready")
    }

    @Test("chargement : état Chargement, déchargement interdit")
    func loading() {
        let dashboard = board(.init(model: embedder, state: "loading", active: 0))
        #expect(dashboard.embeddingsStateText == "Chargement…")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.embeddingsStateText } == "Loading…")
        #expect(!dashboard.canUnloadEmbeddings)
    }

    @Test("erreur : état Erreur, message, déchargement permis pour effacer l'erreur")
    func failed() {
        let dashboard = board(.init(model: nil, state: "error", error: "pooling absent"))
        #expect(dashboard.embeddingsName == "—")
        #expect(dashboard.embeddingsStateText == "Erreur")
        #expect(dashboard.embeddingsErrorText == "pooling absent")
        #expect(!dashboard.canUnloadEmbeddings)
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.embeddingsStateText } == "Error")
    }

    @Test("état inconnu : libellé « État inconnu », fr et en")
    func unknown() {
        let dashboard = board(.init(model: embedder, state: "stopping"))
        #expect(dashboard.embeddingsStateText == "État inconnu")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.embeddingsStateText } == "Unknown state")
    }
}

@Suite("Embeddings : lignes des modèles")
struct EmbeddingsRowTests {
    private func model(_ id: String, kind: String?) -> LocalModel {
        LocalModel(id: id, path: "/m/\(id)", sizeBytes: 1_000_000_000, modelType: "bert", kind: kind)
    }

    @Test("l'embedder chargé est une ligne chargée, un chat du même nom ne l'est pas")
    func loadedEmbedderRule() throws {
        let rows = ModelList.rows(
            local: [model(embedder, kind: "embeddings"), model("qwen", kind: nil)],
            loadedModel: "qwen",
            loadedEmbeddings: embedder,
            search: ""
        )
        let emb = try #require(rows.first { $0.id == embedder })
        #expect(emb.status == .loaded)
        #expect(emb.isEmbeddings)
        #expect(try #require(rows.first { $0.id == "qwen" }).status == .loaded)
        #expect(!(try #require(rows.first { $0.id == "qwen" })).isEmbeddings)
    }

    @Test("un modèle d'embeddings non chargé reste installé, même si le chat tourne")
    func notLoaded() throws {
        let rows = ModelList.rows(
            local: [model(embedder, kind: "embeddings")],
            loadedModel: "qwen",
            search: ""
        )
        #expect(try #require(rows.first).status == .installed)
    }

    @Test("un chat dont l'id est celui de l'embedder n'est pas chargé par la règle des embeddings")
    func chatNotLoadedByEmbedderId() throws {
        let rows = ModelList.rows(
            local: [model(embedder, kind: nil)],
            loadedModel: nil,
            loadedEmbeddings: embedder,
            search: ""
        )
        #expect(try #require(rows.first).status == .installed)
    }
}
