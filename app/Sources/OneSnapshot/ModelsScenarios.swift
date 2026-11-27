import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures de la fenêtre Modèles. Les lignes passent par `ModelList.rows`, comme à l'exécution.
@MainActor
enum ModelsScenarios {
    private static let qwen4 = "mlx-community/Qwen3-4B-4bit"
    private static let llama3 = "mlx-community/Llama-3.2-3B-Instruct-4bit"
    private static let custom = "acme/Vision-VL-2B"
    private static let qwen8 = "mlx-community/Qwen3-8B-4bit"
    private static let gemma = "mlx-community/gemma-3-1b-it-4bit"
    private static let mistral = "mlx-community/Mistral-Small-3.1-24B-4bit"
    private static let llama70 = "mlx-community/Llama-3.3-70B-4bit"

    private static let fetched = Date(timeIntervalSince1970: 1_795_820_000.5)
    private static let fetchedSeconds: Double = 1_795_820_000.5

    private static let quant = Quantization(bits: 4, groupSize: 64)

    private static let local: [LocalModel] = [
        LocalModel(id: qwen4, path: "/models/\(qwen4)", sizeBytes: 2_400_000_000, modelType: "qwen3",
                   quantization: quant, customCode: false, trusted: true),
        LocalModel(id: llama3, path: "/models/\(llama3)", sizeBytes: 1_800_000_000, modelType: "llama",
                   quantization: quant, customCode: false, trusted: true),
        LocalModel(id: custom, path: "/models/\(custom)", sizeBytes: 1_200_000_000, modelType: "custom_vl",
                   quantization: quant, customCode: true, trusted: false),
    ]

    private static let catalog: [CatalogModel] = [
        CatalogModel(id: qwen4, name: "Qwen3 4B", family: "qwen3", sizeBytes: 2_400_000_000, minRamGB: 8,
                     modes: ["normal", "replica"], installed: true),
        CatalogModel(id: llama3, name: "Llama 3.2 3B Instruct", family: "llama", sizeBytes: 1_800_000_000,
                     minRamGB: 8, modes: ["normal", "replica"], installed: true),
        CatalogModel(id: qwen8, name: "Qwen3 8B", family: "qwen3", sizeBytes: 4_600_000_000, minRamGB: 16,
                     modes: ["normal", "replica"]),
        CatalogModel(id: gemma, name: "Gemma 3 1B", family: "gemma3", sizeBytes: 800_000_000, minRamGB: 8,
                     modes: ["normal"]),
        CatalogModel(id: "mlx-community/Qwen3-1.7B-4bit", name: "Qwen3 1.7B", family: "qwen3",
                     sizeBytes: 1_000_000_000, minRamGB: 8, modes: ["normal", "replica"]),
        CatalogModel(id: "mlx-community/Phi-4-4bit", name: "Phi 4", family: "phi", sizeBytes: 8_400_000_000,
                     minRamGB: 16, modes: ["normal"]),
        CatalogModel(id: mistral, name: "Mistral Small 3.1 24B", family: "mistral", sizeBytes: 14_000_000_000,
                     minRamGB: 24, modes: ["normal"]),
        CatalogModel(id: llama70, name: "Llama 3.3 70B", family: "llama", sizeBytes: 40_000_000_000,
                     minRamGB: 48, modes: ["normal"], fits: false),
    ]

    private static let downloads: [DownloadStatus] = [
        DownloadStatus(id: qwen8, state: "running", bytesDone: 1_932_000_000, bytesTotal: 4_600_000_000),
        DownloadStatus(id: gemma, state: "verifying", bytesDone: 0, bytesTotal: 800_000_000),
        DownloadStatus(id: mistral, state: "error", bytesDone: 0, bytesTotal: 14_000_000_000,
                       error: "Téléchargement interrompu : la connexion a été perdue."),
    ]

    private static func rows(
        local: [LocalModel] = local,
        catalog: [CatalogModel] = catalog,
        downloads: [DownloadStatus] = downloads,
        mode: String = "normal",
        search: String = ""
    ) -> [ModelRow] {
        ModelList.rows(local: local, catalog: catalog, downloads: downloads, mode: mode,
                       loadedModel: qwen4, search: search)
    }

    private static func window(
        rows: [ModelRow],
        search: String = "",
        stale: Bool = false,
        unreachable: Bool = false
    ) -> AnyView {
        AnyView(
            ModelsWindowView(
                rows: rows,
                search: search,
                catalogStale: stale,
                catalogError: stale ? "délai dépassé après 10 s" : nil,
                fetchedAt: fetched,
                isUnreachable: unreachable,
                prompt: nil,
                onSearch: { _ in },
                onRefreshCatalog: {},
                onLoad: { _ in },
                onDownload: { _ in },
                onCancelDownload: { _ in },
                onConfirmPrompt: {},
                onDismissPrompt: {}
            )
            .frame(width: 560, height: 480)
        )
    }

    static let all: [Snapshot] = [
        Snapshot(name: "models-mixed", width: 560, view: window(rows: rows())),
        Snapshot(name: "models-empty", width: 560, view: window(rows: rows(
            local: [], catalog: [], downloads: [], mode: "decision"
        ))),
        Snapshot(name: "models-stale", width: 560, view: window(rows: rows(), stale: true)),
        Snapshot(name: "models-unreachable", width: 560, view: window(rows: [], unreachable: true)),
        Snapshot(name: "models-search", width: 560, view: window(
            rows: rows(search: "llama"), search: "llama"
        )),
        Snapshot(name: "models-prompt-code", width: 380, view: AnyView(ModelPromptView(
            prompt: .approveCode(modelID: custom, files: [
                "tokenizer.py",
                "sub/modeling_vision.py",
                "configuration_vl.py",
            ]),
            onCancel: {},
            onConfirm: {}
        ))),
        Snapshot(name: "models-prompt-toolarge", width: 380, view: AnyView(ModelPromptView(
            prompt: .tooLarge(
                modelID: llama70,
                sizeText: ModelList.sizeText(40_000_000_000),
                ramText: ModelList.ramText(34_359_738_368)
            ),
            onCancel: {},
            onConfirm: {}
        ))),
    ]
}
