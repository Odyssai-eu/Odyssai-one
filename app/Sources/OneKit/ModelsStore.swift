import Foundation
import Observation

/// Ce qu'il faut confirmer ou afficher après une action sur un modèle.
public enum Prompt: Sendable, Equatable {
    /// Réponse 428 : le modèle contient du code Python non approuvé.
    case approveCode(modelID: String, files: [String])
    /// Réponse 422 `model_too_large`.
    case tooLarge(modelID: String, sizeText: String, ramText: String)
    /// Toute autre erreur : message du serveur, ou « Moteur injoignable ».
    case error(String)
}

/// Fenêtre Modèles : modèles présents dans le dossier des modèles, chargement. Tient l'état et les actions ;
/// `rows` est la présentation calculée par `ModelList`.
@MainActor
@Observable
public final class ModelsStore {
    /// Texte de recherche ; `rows` le filtre.
    public var search = ""

    public private(set) var loadedModel: String?
    /// Id du modèle d'embeddings chargé ; nil pendant son chargement, en erreur, ou sans modèle.
    public private(set) var loadedEmbeddings: String?
    public private(set) var local: [LocalModel] = []
    /// Dossier des modèles, tel que `GET /admin/config` le rend (`models_dir`).
    public private(set) var modelsDir: String?
    public private(set) var isUnreachable = false
    public private(set) var prompt: Prompt?

    /// Modèles dont le code a été approuvé pendant cette session de fenêtre.
    @ObservationIgnored private var approvedCode: Set<String> = []
    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let pollInterval: TimeInterval
    /// Vrai entre `start()` et `stop()` : la fenêtre est ouverte.
    @ObservationIgnored private var isOpen = false
    @ObservationIgnored private var loopTask: Task<Void, Never>?
    @ObservationIgnored private var loopID = UUID()

    public init(client: EngineClient, pollInterval: TimeInterval = 1) {
        self.client = client
        self.pollInterval = pollInterval
    }

    /// Présentation des modèles selon la recherche et l'état.
    public var rows: [ModelRow] {
        ModelList.rows(local: local, loadedModel: loadedModel, loadedEmbeddings: loadedEmbeddings, search: search)
    }

    // MARK: - Fenêtre

    /// La fenêtre s'ouvre : relecture immédiate, puis relecture périodique tant qu'elle reste ouverte.
    public func start() {
        isOpen = true
        ensureLoop()
    }

    /// La fenêtre se ferme : la relecture périodique s'arrête.
    public func stop() {
        isOpen = false
        loopTask?.cancel()
        loopTask = nil
    }

    // MARK: - Lecture

    /// Relit l'état, les modèles du dossier et le dossier lui-même.
    public func refresh() async {
        do {
            let state = try await client.state()
            loadedModel = state.model
            loadedEmbeddings = state.embeddings?.loadedModel
            local = try await get(LocalModelsPage.self, "/admin/models/local").models
            modelsDir = try await get(EngineConfig.self, "/admin/config").modelsDir
            isUnreachable = false
        } catch {
            reportTransport(error)
        }
    }

    // MARK: - Actions

    /// Charge un modèle. 428 ou 422 `model_too_large` ouvrent une confirmation ; le reste devient `.error`.
    public func load(id: String, force: Bool = false, allowCode: Bool = false) async {
        do {
            _ = try await client.post("/admin/load", body: [
                "model": id,
                "force": force,
                "allow_code": allowCode,
            ])
            prompt = nil
            await refresh()
        } catch {
            prompt = loadPrompt(for: error, modelID: id)
        }
    }

    /// Confirme la demande affichée : approbation du code, ou chargement forcé malgré la taille.
    public func confirmPrompt() async {
        guard let current = prompt else {
            return
        }
        prompt = nil
        switch current {
        case .approveCode(let modelID, _):
            approvedCode.insert(modelID)
            await load(id: modelID, force: false, allowCode: true)
        case .tooLarge(let modelID, _, _):
            await load(id: modelID, force: true, allowCode: approvedCode.contains(modelID))
        case .error:
            break
        }
    }

    /// Ferme la demande affichée sans rien envoyer au serveur.
    public func dismissPrompt() {
        prompt = nil
    }

    // MARK: - Relecture périodique

    /// Une seule boucle à la fois ; elle s'arrête quand la fenêtre se ferme.
    private func ensureLoop() {
        guard loopTask == nil else {
            return
        }
        let id = UUID()
        loopID = id
        loopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let model = self, model.isOpen else {
                    break
                }
                await model.refresh()
                try? await Task.sleep(for: .seconds(model.pollInterval))
            }
            if let model = self, model.loopID == id {
                model.loopTask = nil
            }
        }
    }

    // MARK: - Réponses

    /// Une erreur de transport marque le moteur injoignable ; les autres erreurs laissent l'état tel quel.
    private func reportTransport(_ error: Error) {
        if error is URLError {
            isUnreachable = true
        }
    }

    private func loadPrompt(for error: Error, modelID: String) -> Prompt {
        guard let (status, detail) = httpFailure(error) else {
            reportTransport(error)
            return .error(CommandCenter.message(for: error))
        }
        if status == 428 {
            return .approveCode(modelID: modelID, files: detail?.files ?? [])
        }
        if status == 422, detail?.type == "model_too_large" {
            return .tooLarge(
                modelID: modelID,
                sizeText: ModelList.sizeText(detail?.sizeBytes),
                ramText: ModelList.ramText(detail?.ramBytes)
            )
        }
        return .error(CommandCenter.message(for: error))
    }

    /// Statut et détail d'une erreur HTTP du serveur ; `nil` pour une erreur de transport.
    private func httpFailure(_ error: Error) -> (Int, ServerErrorBody.Detail?)? {
        guard let engineError = error as? EngineClientError,
              case .http(let status, _, _, let body) = engineError else {
            return nil
        }
        return (status, ServerErrorBody.detail(in: body))
    }

    // MARK: - Décodage

    private func get<T: Decodable>(_ type: T.Type, _ path: String) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.get(path))
    }
}
