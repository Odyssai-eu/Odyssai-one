import Foundation
import Observation

/// What must be confirmed or shown after an action on a model.
public enum Prompt: Sendable, Equatable {
    /// 428 response: the model contains unapproved Python code.
    case approveCode(modelID: String, files: [String])
    /// 422 `model_too_large` response.
    case tooLarge(modelID: String, sizeText: String, ramText: String)
    /// Any other error: server message, or "Engine unreachable".
    case error(String)
}

/// Models window: models in the models folder, loading. Holds state and actions;
/// `rows` is the presentation computed by `ModelList`.
@MainActor
@Observable
public final class ModelsStore {
    /// Search text; `rows` filters on it.
    public var search = ""

    public private(set) var loadedModel: String?
    /// Id of the loaded embeddings model; nil while loading, on error, or with no model.
    public private(set) var loadedEmbeddings: String?
    public private(set) var local: [LocalModel] = []
    /// Models folder, as `GET /admin/config` returns it (`models_dir`).
    public private(set) var modelsDir: String?
    public private(set) var isUnreachable = false
    public private(set) var prompt: Prompt?

    /// Models whose code was approved during this window session.
    @ObservationIgnored private var approvedCode: Set<String> = []
    @ObservationIgnored private let client: EngineClient
    @ObservationIgnored private let pollInterval: TimeInterval
    /// True between `start()` and `stop()`: the window is open.
    @ObservationIgnored private var isOpen = false
    @ObservationIgnored private var loopTask: Task<Void, Never>?
    @ObservationIgnored private var loopID = UUID()

    public init(client: EngineClient, pollInterval: TimeInterval = 1) {
        self.client = client
        self.pollInterval = pollInterval
    }

    /// Presentation of the models according to search and state.
    public var rows: [ModelRow] {
        ModelList.rows(local: local, loadedModel: loadedModel, loadedEmbeddings: loadedEmbeddings, search: search)
    }

    // MARK: - Window

    /// The window opens: immediate refresh, then periodic refresh while it stays open.
    public func start() {
        isOpen = true
        ensureLoop()
    }

    /// The window closes: periodic refresh stops.
    public func stop() {
        isOpen = false
        loopTask?.cancel()
        loopTask = nil
    }

    // MARK: - Reading

    /// Re-reads the state, the models in the folder and the folder itself.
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

    /// Loads a model. 428 or 422 `model_too_large` open a confirmation; the rest becomes `.error`.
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

    /// Confirms the displayed request: code approval, or forced load despite the size.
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

    /// Closes the displayed prompt without sending anything to the server.
    public func dismissPrompt() {
        prompt = nil
    }

    // MARK: - Periodic refresh

    /// A single loop at a time; it stops when the window closes.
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

    // MARK: - Responses

    /// A transport error marks the engine as unreachable; other errors leave the state as is.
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

    /// Status and detail of an HTTP error from the server; `nil` for a transport error.
    private func httpFailure(_ error: Error) -> (Int, ServerErrorBody.Detail?)? {
        guard let engineError = error as? EngineClientError,
              case .http(let status, _, _, let body) = engineError else {
            return nil
        }
        return (status, ServerErrorBody.detail(in: body))
    }

    // MARK: - Decoding

    private func get<T: Decodable>(_ type: T.Type, _ path: String) async throws -> T {
        try JSONDecoder().decode(T.self, from: try await client.get(path))
    }
}
