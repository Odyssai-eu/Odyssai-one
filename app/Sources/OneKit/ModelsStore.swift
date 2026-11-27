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

/// Fenêtre Modèles : liste installée + catalogue, chargement, téléchargement. Tient l'état et les actions ;
/// `rows` est la présentation calculée par `ModelList`.
@MainActor
@Observable
public final class ModelsStore {
    /// Texte de recherche ; `rows` le filtre.
    public var search = ""

    public private(set) var mode = "normal"
    public private(set) var loadedModel: String?
    public private(set) var local: [LocalModel] = []
    public private(set) var catalog: [CatalogModel] = []
    public private(set) var downloads: [DownloadStatus] = []
    public private(set) var catalogStale = false
    public private(set) var catalogError: String?
    public private(set) var fetchedAt: Date?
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

    /// Présentation des modèles selon le mode, la recherche et l'état.
    public var rows: [ModelRow] {
        ModelList.rows(local: local, catalog: catalog, downloads: downloads, mode: mode,
                       loadedModel: loadedModel, search: search)
    }

    // MARK: - Fenêtre

    /// La fenêtre s'ouvre : lecture complète, puis sondage des téléchargements tant qu'elle reste ouverte.
    public func start() {
        isOpen = true
        Task { await refresh() }
        ensureLoop()
    }

    /// La fenêtre se ferme. Le sondage continue seulement si un téléchargement est encore actif.
    public func stop() {
        isOpen = false
        if !hasActiveDownload {
            loopTask?.cancel()
            loopTask = nil
        }
    }

    // MARK: - Lecture

    /// Relit l'état, les modèles locaux, le catalogue et les téléchargements.
    public func refresh() async {
        do {
            let state = try await client.state()
            mode = state.mode
            loadedModel = state.model
            local = try await get(LocalModelsPage.self, "/admin/models/local").models
            downloads = try await get(DownloadsPage.self, "/admin/downloads").downloads
            isUnreachable = false
        } catch {
            reportTransport(error)
            return
        }
        do {
            applyCatalog(try await get(CatalogSnapshot.self, "/admin/catalog"))
        } catch {
            reportCatalogFailure(error)
        }
    }

    /// Demande au serveur de relire le catalogue distant.
    public func refreshCatalog() async {
        do {
            applyCatalog(try await decodePost(CatalogSnapshot.self, "/admin/catalog/refresh", body: nil))
            isUnreachable = false
        } catch {
            reportCatalogFailure(error)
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

    /// Lance un téléchargement du catalogue.
    public func download(id: String) async {
        do {
            let status = try await decodePost(DownloadStatus.self, "/admin/download", body: ["id": id])
            upsert(status)
            isUnreachable = false
            ensureLoop()
        } catch {
            prompt = downloadFailure(for: error)
        }
    }

    /// Annule un téléchargement en cours.
    public func cancelDownload(id: String) async {
        do {
            _ = try await client.post("/admin/download/cancel", body: ["id": id])
            await refresh()
        } catch {
            reportTransport(error)
            prompt = .error(CommandCenter.message(for: error))
        }
    }

    // MARK: - Sondage

    private var hasActiveDownload: Bool {
        downloads.contains { $0.isActive }
    }

    /// Une seule boucle à la fois ; elle s'arrête d'elle-même quand il n'y a plus rien à suivre.
    private func ensureLoop() {
        guard loopTask == nil else {
            return
        }
        let id = UUID()
        loopID = id
        loopTask = Task { [weak self] in
            while !Task.isCancelled {
                guard let model = self, model.isOpen || model.hasActiveDownload else {
                    break
                }
                await model.tick()
                try? await Task.sleep(for: .seconds(model.pollInterval))
            }
            if let model = self, model.loopID == id {
                model.loopTask = nil
            }
        }
    }

    /// Hors ligne : relit tout. Sinon, relit les téléchargements, et tout relire quand l'un vient de finir.
    private func tick() async {
        if isUnreachable {
            await refresh()
            return
        }
        let before = Set(downloads.filter(\.isActive).map(\.id))
        do {
            downloads = try await get(DownloadsPage.self, "/admin/downloads").downloads
            isUnreachable = false
        } catch {
            reportTransport(error)
            return
        }
        let after = Set(downloads.filter(\.isActive).map(\.id))
        if !before.subtracting(after).isEmpty {
            await refresh()
        }
    }

    // MARK: - Réponses

    private func upsert(_ status: DownloadStatus) {
        downloads.removeAll { $0.id == status.id }
        downloads.append(status)
    }

    private func applyCatalog(_ snapshot: CatalogSnapshot) {
        catalog = snapshot.models
        catalogStale = snapshot.stale
        catalogError = snapshot.error
        fetchedAt = snapshot.fetchedAt.map { Date(timeIntervalSince1970: $0) }
    }

    private func reportCatalogFailure(_ error: Error) {
        reportTransport(error)
        catalogStale = true
        catalogError = CommandCenter.message(for: error)
    }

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

    private func downloadFailure(for error: Error) -> Prompt {
        if let (status, detail) = httpFailure(error), status == 507, let detail {
            let missing = max(0, (detail.neededBytes ?? 0) - (detail.freeBytes ?? 0))
            return .error("Espace disque insuffisant : il manque \(ModelList.sizeText(missing)).")
        }
        reportTransport(error)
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

    private func decodePost<T: Decodable>(_ type: T.Type, _ path: String, body: [String: any Sendable]?) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.post(path, body: body))
    }
}
