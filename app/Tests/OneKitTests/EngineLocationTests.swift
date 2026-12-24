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

    @Test("bundle mode, without a second interpreter")
    func bundleMode() {
        let result = EngineLocation.resolve(
            resourceURL: resources,
            environment: [:],
            fileExists: existing(bundlePath("python/bin/python3.12"), bundlePath("engine"))
        )
        guard case .success(let location) = result else {
            Issue.record("expected success, got \(result)")
            return
        }
        #expect(location.python.path == bundlePath("python/bin/python3.12"))
        #expect(location.engine.path == bundlePath("engine"))
        #expect(location.mlxvlmPython == nil)
    }

    @Test("bundle mode with python-mlxvlm present")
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
            Issue.record("expected success, got \(result)")
            return
        }
        #expect(location.mlxvlmPython?.path == bundlePath("python-mlxvlm/bin/python3.12"))
    }

    @Test("resourceURL nil: falls back to the variables")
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
            Issue.record("expected success, got \(result)")
            return
        }
        #expect(location.python.path == "/opt/py/bin/python")
        #expect(location.engine.path == "/opt/engine")
        #expect(location.mlxvlmPython == nil)
    }

    @Test("valid variables, with a second interpreter")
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
            Issue.record("expected success, got \(result)")
            return
        }
        #expect(location.mlxvlmPython?.path == "/opt/mlx")
    }

    @Test("ODYSSAI_ONE_PYTHON missing")
    func missingPythonVariable() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: ["ODYSSAI_ONE_ENGINE": "/opt/engine"],
            fileExists: existing("/opt/engine")
        )
        #expect(result == .failure(.missing("ODYSSAI_ONE_PYTHON")))
    }

    @Test("ODYSSAI_ONE_PYTHON empty treated as missing")
    func emptyPythonVariable() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: ["ODYSSAI_ONE_PYTHON": "", "ODYSSAI_ONE_ENGINE": "/opt/engine"],
            fileExists: existing("/opt/engine")
        )
        #expect(result == .failure(.missing("ODYSSAI_ONE_PYTHON")))
    }

    @Test("nonexistent interpreter path")
    func missingPythonPath() {
        let result = EngineLocation.resolve(
            resourceURL: nil,
            environment: ["ODYSSAI_ONE_PYTHON": "/opt/py", "ODYSSAI_ONE_ENGINE": "/opt/engine"],
            fileExists: existing("/opt/engine")
        )
        #expect(result == .failure(.missing("/opt/py")))
    }

    @Test("ODYSSAI_ONE_PYTHON_MLXVLM missing: nil, not an error")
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
            Issue.record("expected success, got \(result)")
            return
        }
        #expect(location.mlxvlmPython == nil)
    }
}
