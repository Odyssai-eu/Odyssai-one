import AppKit
import OneKit
import OneUI
import SwiftUI

/// Contenu de la fenêtre Modèles : lit l'état observable du moteur et le transmet à `ModelsWindowView`.
struct ModelsScene: View {
    let engine: EngineHost

    var body: some View {
        ModelsContainer(store: engine.models)
    }
}

/// Lien entre `ModelsStore` et la vue. Sans store (le moteur n'a pas pu être lancé), la fenêtre affiche « Moteur injoignable ».
struct ModelsContainer: View {
    let store: ModelsStore?

    var body: some View {
        let model = store
        ModelsWindowView(
            rows: model?.rows ?? [],
            search: model?.search ?? "",
            modelsDir: model?.modelsDir,
            isUnreachable: model?.isUnreachable ?? true,
            prompt: model?.prompt,
            onSearch: { text in model?.search = text },
            onOpenFolder: {
                if let path = model?.modelsDir {
                    NSWorkspace.shared.open(URL(fileURLWithPath: path, isDirectory: true))
                }
            },
            onLoad: { id in Task { await model?.load(id: id) } },
            onConfirmPrompt: { Task { await model?.confirmPrompt() } },
            onDismissPrompt: { model?.dismissPrompt() }
        )
        .onAppear { model?.start() }
        .onDisappear { model?.stop() }
    }
}
