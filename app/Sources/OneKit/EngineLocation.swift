import Foundation

/// Où se trouvent l'interpréteur Python et le dossier du moteur. Résolution pure : les accès disque
/// passent par `fileExists`, injecté pour les tests.
public struct EngineLocation: Sendable, Equatable {
    /// Interpréteur qui lance `one.server`.
    public var python: URL
    /// Dossier qui contient `one/` et `vendor/` ; il devient `PYTHONPATH`.
    public var engine: URL
    /// Second interpréteur pour le mode decision, s'il existe.
    public var mlxvlmPython: URL?

    public enum Failure: Error, Equatable {
        /// Nom de la variable manquante, ou chemin introuvable.
        case missing(String)
    }

    public init(python: URL, engine: URL, mlxvlmPython: URL? = nil) {
        self.python = python
        self.engine = engine
        self.mlxvlmPython = mlxvlmPython
    }

    /// Dans un bundle : Contents/Resources/python/bin/python3.12 et Contents/Resources/engine,
    /// et Contents/Resources/python-mlxvlm/bin/python3.12 s'il existe.
    /// Hors bundle : variables ODYSSAI_ONE_PYTHON et ODYSSAI_ONE_ENGINE (obligatoires),
    /// ODYSSAI_ONE_PYTHON_MLXVLM (optionnelle).
    public static func resolve(resourceURL: URL?, environment: [String: String],
                               fileExists: (String) -> Bool) -> Result<EngineLocation, Failure> {
        if let resourceURL {
            let python = resourceURL.appendingPathComponent("python/bin/python3.12")
            if fileExists(python.path) {
                let engine = resourceURL.appendingPathComponent("engine")
                guard fileExists(engine.path) else {
                    return .failure(.missing(engine.path))
                }
                let mlxvlm = resourceURL.appendingPathComponent("python-mlxvlm/bin/python3.12")
                return .success(EngineLocation(
                    python: python,
                    engine: engine,
                    mlxvlmPython: fileExists(mlxvlm.path) ? mlxvlm : nil
                ))
            }
        }

        guard let pythonPath = nonEmpty(environment["ODYSSAI_ONE_PYTHON"]) else {
            return .failure(.missing("ODYSSAI_ONE_PYTHON"))
        }
        guard fileExists(pythonPath) else {
            return .failure(.missing(pythonPath))
        }
        guard let enginePath = nonEmpty(environment["ODYSSAI_ONE_ENGINE"]) else {
            return .failure(.missing("ODYSSAI_ONE_ENGINE"))
        }
        guard fileExists(enginePath) else {
            return .failure(.missing(enginePath))
        }
        var mlxvlmPython: URL?
        if let mlxvlmPath = nonEmpty(environment["ODYSSAI_ONE_PYTHON_MLXVLM"]), fileExists(mlxvlmPath) {
            mlxvlmPython = URL(fileURLWithPath: mlxvlmPath)
        }
        return .success(EngineLocation(
            python: URL(fileURLWithPath: pythonPath),
            engine: URL(fileURLWithPath: enginePath),
            mlxvlmPython: mlxvlmPython
        ))
    }

    private static func nonEmpty(_ value: String?) -> String? {
        guard let value, !value.isEmpty else {
            return nil
        }
        return value
    }
}
