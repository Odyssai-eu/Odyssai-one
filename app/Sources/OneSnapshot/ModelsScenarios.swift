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
    private static let llama70 = "mlx-community/Llama-3.3-70B-4bit"

    private static let folder = "/Users/exemple/Library/Application Support/Odyssai-one/models"

    private static let quant = Quantization(bits: 4, groupSize: 64)

    private static let local: [LocalModel] = [
        LocalModel(id: qwen4, path: "\(folder)/\(qwen4)", sizeBytes: 2_400_000_000, modelType: "qwen3",
                   quantization: quant, customCode: false, trusted: true),
        LocalModel(id: llama3, path: "\(folder)/\(llama3)", sizeBytes: 1_800_000_000, modelType: "llama",
                   quantization: quant, customCode: false, trusted: true),
        LocalModel(id: custom, path: "\(folder)/\(custom)", sizeBytes: 1_200_000_000, modelType: "custom_vl",
                   quantization: quant, customCode: true, trusted: false),
    ]

    private static func rows(local: [LocalModel] = local, search: String = "") -> [ModelRow] {
        ModelList.rows(local: local, loadedModel: qwen4, search: search)
    }

    private static func window(
        rows: [ModelRow],
        search: String = "",
        modelsDir: String? = folder,
        unreachable: Bool = false
    ) -> AnyView {
        AnyView(
            ModelsWindowView(
                rows: rows,
                search: search,
                modelsDir: modelsDir,
                isUnreachable: unreachable,
                prompt: nil,
                onSearch: { _ in },
                onOpenFolder: {},
                onLoad: { _ in },
                onConfirmPrompt: {},
                onDismissPrompt: {}
            )
            .frame(width: 560, height: 480)
        )
    }

    static let all: [Snapshot] = [
        Snapshot(name: "models-mixed", width: 560, view: window(rows: rows())),
        Snapshot(name: "models-folder-empty", width: 560, view: window(rows: rows(local: []))),
        Snapshot(name: "models-unreachable", width: 560, view: window(rows: [], modelsDir: nil, unreachable: true)),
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
