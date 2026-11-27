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
            catalogStale: model?.catalogStale ?? false,
            catalogError: model?.catalogError,
            fetchedAt: model?.fetchedAt,
            isUnreachable: model?.isUnreachable ?? true,
            prompt: model?.prompt,
            onSearch: { text in model?.search = text },
            onRefreshCatalog: { Task { await model?.refreshCatalog() } },
            onLoad: { id in Task { await model?.load(id: id) } },
            onDownload: { id in Task { await model?.download(id: id) } },
            onCancelDownload: { id in Task { await model?.cancelDownload(id: id) } },
            onConfirmPrompt: { Task { await model?.confirmPrompt() } },
            onDismissPrompt: { model?.dismissPrompt() }
        )
        .onAppear { model?.start() }
        .onDisappear { model?.stop() }
    }
}
