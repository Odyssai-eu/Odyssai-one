import Foundation

/// Where the Python interpreter and the engine folder are located. Pure resolution: disk access
/// goes through `fileExists`, injected for tests.
public struct EngineLocation: Sendable, Equatable {
    /// Interpreter that launches `one.server`.
    public var python: URL
    /// Folder containing `one/` and `vendor/`; it becomes `PYTHONPATH`.
    public var engine: URL
    /// Second interpreter for decision mode, if it exists.
    public var mlxvlmPython: URL?

    public enum Failure: Error, Equatable {
        /// Name of the missing variable, or path not found.
        case missing(String)
    }

    public init(python: URL, engine: URL, mlxvlmPython: URL? = nil) {
        self.python = python
        self.engine = engine
        self.mlxvlmPython = mlxvlmPython
    }

    /// In a bundle: Contents/Resources/python/bin/python3.12 and Contents/Resources/engine,
    /// and Contents/Resources/python-mlxvlm/bin/python3.12 if it exists.
    /// Outside a bundle: ODYSSAI_ONE_PYTHON and ODYSSAI_ONE_ENGINE variables (required),
    /// ODYSSAI_ONE_PYTHON_MLXVLM (optional).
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
