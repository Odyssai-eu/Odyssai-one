import Foundation
import OneKit
import OneUI
import SwiftUI

/// Captures de l'onglet Modèles (dans le tableau de bord) et des feuilles de confirmation.
/// Les lignes passent par `ModelList.rows`, comme à l'exécution.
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

    static let all: [Snapshot] = [
        DashboardScenarios.snapshot("dashboard-models", section: .models, dashboard: Dashboard(
            state: Scenario.state(runner: "ready", model: qwen4, tps: 31.5),
            memory: Scenario.memory(used: 18.2, total: 32)
        ), models: ModelsPanel(rows: rows(), modelsDir: folder)),
        DashboardScenarios.snapshot("dashboard-models-empty", section: .models, dashboard: Dashboard(
            state: Scenario.state(),
            memory: Scenario.memory(used: 9.6, total: 32)
        ), models: ModelsPanel(rows: rows(local: []), modelsDir: folder)),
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
