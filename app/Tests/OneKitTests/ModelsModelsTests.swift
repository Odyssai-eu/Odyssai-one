import Foundation
import Testing
import OneKit

/// Réponse réelle de GET /admin/models/local, copiée telle quelle.
private let realLocalJSON = #"""
{"models":[{"id":"mlx-community/Qwen3-4B-4bit","path":"/Users/x/Library/Application Support/Odyssai-one/models/mlx-community/Qwen3-4B-4bit","size_bytes":2400000000,"model_type":"qwen3","quantization":{"group_size":64,"bits":4},"custom_code":false,"trusted":true}]}
"""#

/// Même forme, avec les champs à `null` et des clés en plus.
private let nullableLocalJSON = #"""
{"models":[{"id":"acme/Vision","path":"/m/acme","size_bytes":null,"model_type":null,"quantization":null,"custom_code":true,"trusted":false,"futur":{"a":[1,2]}}]}
"""#

private let downloadsJSON = #"""
{"downloads":[{"id":"a/b","state":"running","bytes_done":42,"bytes_total":100,"error":null},{"id":"c/d","state":"error","bytes_done":0,"bytes_total":0,"error":"réseau"}]}
"""#

private struct LocalPage: Decodable {
    let models: [LocalModel]
}

private struct DownloadsPage: Decodable {
    let downloads: [DownloadStatus]
}

private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(json.utf8))
}

@Suite("Décodage des modèles")
struct ModelsModelsTests {
    @Test("réponse réelle de /admin/models/local")
    func realLocal() throws {
        let page = try decode(LocalPage.self, realLocalJSON)
        let model = try #require(page.models.first)
        #expect(model.id == "mlx-community/Qwen3-4B-4bit")
        #expect(model.path == "/Users/x/Library/Application Support/Odyssai-one/models/mlx-community/Qwen3-4B-4bit")
        #expect(model.sizeBytes == 2_400_000_000)
        #expect(model.modelType == "qwen3")
        #expect(model.quantization == Quantization(bits: 4, groupSize: 64))
        #expect(model.customCode == false)
        #expect(model.trusted == true)
    }

    @Test("null et clés en plus : valeurs absentes, rien ne casse")
    func nullableLocal() throws {
        let model = try #require(try decode(LocalPage.self, nullableLocalJSON).models.first)
        #expect(model.sizeBytes == nil)
        #expect(model.modelType == nil)
        #expect(model.quantization == nil)
        #expect(model.customCode == true)
        #expect(model.trusted == false)
    }

    @Test("téléchargements : état, octets et erreur")
    func downloads() throws {
        let page = try decode(DownloadsPage.self, downloadsJSON)
        #expect(page.downloads == [
            DownloadStatus(id: "a/b", state: "running", bytesDone: 42, bytesTotal: 100, error: nil),
            DownloadStatus(id: "c/d", state: "error", bytesDone: 0, bytesTotal: 0, error: "réseau"),
        ])
        #expect(page.downloads[0].isActive)
        #expect(page.downloads[1].isActive == false)
    }
}
