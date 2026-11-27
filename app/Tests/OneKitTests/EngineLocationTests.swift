import Foundation
import Testing
import OneKit

@Suite("EngineLocation.resolve")
struct EngineLocationTests {
    private let resources = URL(fileURLWithPath: "/Applications/Odyssai-one.app/Contents/Resources")

    private func bundlePath(_ relative: String) -> String {
        resources.appendingPathComponent(relative).path
    }

    private func existing(_ paths: String...) -> (String) -> Bool {
        let known = Set(paths)
        return { known.contains($0) }
    }

    @Test("mode bundle, sans second interpréteur")
    func bundleMode() {
        let result = EngineLocation.resolve(
            resourceURL: resources,
            environment: [:],
            fileExists: existing(bundlePath("python/bin/python3.12"), bundlePath("engine"))
        )
        guard case .success(let location) = result else {
            Issue.record("succès attendu, reçu \(result)")
            return
        }
        #expect(location.python.path == bundlePath("python/bin/python3.12"))
        #expect(location.engine.path == bundlePath("engine"))
        #expect(location.mlxvlmPython == nil)
    }

    @Test("mode bundle avec python-mlxvlm présent")
    func bundleModeWithMlxvlm() {
        let result = EngineLocation.resolve(
            resourceURL: resources,
            environment: [:],
            fileExists: existing(
                bundlePath("python/bin/python3.12"),
                bundlePath("engine"),
                bundlePath("python-mlxvlm/bin/python3.12")
            )
        )
        guard case .success(let location) = result else {
            Issue.record("succès attendu, reçu \(result)")
            return
        }
        #expect(location.mlxvlmPython?.path == bundlePath("python-mlxvlm/bin/python3.12"))
    }

    @Test("resourceURL nil : passe par les variables")
    func nilResourceURLUsesEnvironment() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: [
                "ODYSSAI_ONE_PYTHON": "/opt/py/bin/python",
                "ODYSSAI_ONE_ENGINE": "/opt/engine",
            ],
            fileExists: existing("/opt/py/bin/python", "/opt/engine")
        )
        guard case .success(let location) = result else {
            Issue.record("succès attendu, reçu \(result)")
            return
        }
        #expect(location.python.path == "/opt/py/bin/python")
        #expect(location.engine.path == "/opt/engine")
        #expect(location.mlxvlmPython == nil)
    }

    @Test("variables valides, avec second interpréteur")
    func validEnvironment() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: [
                "ODYSSAI_ONE_PYTHON": "/opt/py",
                "ODYSSAI_ONE_ENGINE": "/opt/engine",
                "ODYSSAI_ONE_PYTHON_MLXVLM": "/opt/mlx",
            ],
            fileExists: existing("/opt/py", "/opt/engine", "/opt/mlx")
        )
        guard case .success(let location) = result else {
            Issue.record("succès attendu, reçu \(result)")
            return
        }
        #expect(location.mlxvlmPython?.path == "/opt/mlx")
    }

    @Test("ODYSSAI_ONE_PYTHON absente")
    func missingPythonVariable() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: ["ODYSSAI_ONE_ENGINE": "/opt/engine"],
            fileExists: existing("/opt/engine")
        )
        #expect(result == .failure(.missing("ODYSSAI_ONE_PYTHON")))
    }

    @Test("ODYSSAI_ONE_PYTHON vide traitée comme absente")
    func emptyPythonVariable() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: ["ODYSSAI_ONE_PYTHON": "", "ODYSSAI_ONE_ENGINE": "/opt/engine"],
            fileExists: existing("/opt/engine")
        )
        #expect(result == .failure(.missing("ODYSSAI_ONE_PYTHON")))
    }

    @Test("chemin de l'interpréteur inexistant")
    func missingPythonPath() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: ["ODYSSAI_ONE_PYTHON": "/opt/py", "ODYSSAI_ONE_ENGINE": "/opt/engine"],
            fileExists: existing("/opt/engine")
        )
        #expect(result == .failure(.missing("/opt/py")))
    }

    @Test("ODYSSAI_ONE_PYTHON_MLXVLM inexistante : nil, pas une erreur")
    func missingMlxvlmIsOptional() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: [
                "ODYSSAI_ONE_PYTHON": "/opt/py",
                "ODYSSAI_ONE_ENGINE": "/opt/engine",
                "ODYSSAI_ONE_PYTHON_MLXVLM": "/opt/mlx",
            ],
            fileExists: existing("/opt/py", "/opt/engine")
        )
        guard case .success(let location) = result else {
            Issue.record("succès attendu, reçu \(result)")
            return
        }
        #expect(location.mlxvlmPython == nil)
    }
}
