import Foundation
import Testing
@testable import OneKit

/// Language choice: "System" resolution, persistence, and texts in both languages.
/// The French texts are the defaults of `Copy` (no test changes the app's language); the English assertions
/// pin the language of the single test task, so as not to affect other tests running in parallel.
@Suite("Language: resolution and persistence")
struct LanguageResolutionTests {
    @Test("system: fr if the first language starts with fr", arguments: [
        (["fr-FR", "en-US"], Language.fr),
        (["fr-CA"], Language.fr),
        (["en-US"], Language.en),
        (["de-DE"], Language.en),
        ([String](), Language.en),
    ])
    func systemResolution(preferred: [String], expected: Language) {
        #expect(Language.resolve(.system, preferred: preferred) == expected)
    }

    @Test("an explicit choice does not depend on the system languages")
    func explicitChoiceWins() {
        #expect(Language.resolve(.en, preferred: ["fr-FR"]) == .en)
        #expect(Language.resolve(.fr, preferred: ["en-US"]) == .fr)
    }
}

@MainActor
@Suite("Language: persisted setting")
struct LanguageStoreTests {
    /// `UserDefaults` domain private to each test, never `.standard`.
    private func makeDefaults() -> (UserDefaults, String) {
        let name = "odyssai-one.tests.language.\(UUID().uuidString)"
        return (UserDefaults(suiteName: name)!, name)
    }

    /// Values received by `apply`, readable from the closure (Sendable).
    private final class Applied: @unchecked Sendable {
        var values: [Language] = []
    }

    @Test("default value: system, with nothing stored")
    func defaultIsSystem() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        let store = LanguageStore(defaults: defaults, preferredLanguages: { ["en-US"] }, apply: { _ in })
        #expect(store.choice == .system)
        #expect(store.resolved == .en)
    }

    @Test("the choice survives a new store on the same domain")
    func choiceIsPersisted() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        let first = LanguageStore(defaults: defaults, preferredLanguages: { ["en-US"] }, apply: { _ in })
        first.setChoice(.fr)
        let second = LanguageStore(defaults: defaults, preferredLanguages: { ["en-US"] }, apply: { _ in })
        #expect(second.choice == .fr)
        #expect(second.resolved == .fr)
    }

    @Test("a change is applied right away, with the effective language")
    func changeIsApplied() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        let applied = Applied()
        let store = LanguageStore(defaults: defaults, preferredLanguages: { ["fr-FR"] }, apply: { applied.values.append($0) })
        #expect(applied.values == [.fr])
        store.setChoice(.system)
        store.setChoice(.en)
        #expect(applied.values == [.fr, .fr, .en])
    }

    @Test("an unknown value in the settings falls back to system")
    func unknownStoredValueFallsBack() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        defaults.set("klingon", forKey: LanguageStore.defaultsKey)
        let store = LanguageStore(defaults: defaults, apply: { _ in })
        #expect(store.choice == .system)
    }
}

@Suite("Language: texts in both languages")
struct LanguageTextTests {
    @Test("status texts, in French then in English")
    func statusTexts() {
        let state = ServerState(mode: "normal", server: "stopped", runner: "absent", model: nil, queue: 0,
                                tps: nil, error: nil, endpoint: nil)
        let dashboard = Dashboard(state: state, memory: nil)
        #expect(dashboard.statusText == "Service suspendu")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.statusText } == "Service suspended")
        #expect(Copy.$pinnedLanguage.withValue(.en) { Commands.label(for: .unload) } == "Unload")
        #expect(Commands.label(for: .unload) == "Décharger")
    }

    @Test("parametric text: model name in the sentence")
    func parametricText() {
        let event = ActivityEvent(seq: 1, ts: 0, kind: "load", detail: ["model": .string("qwen-4b")])
        #expect(ActivityFormat.label(for: event) == "Chargement de qwen-4b")
        #expect(Copy.$pinnedLanguage.withValue(.en) { ActivityFormat.label(for: event) } == "Loading qwen-4b")
    }

    @Test("numbers: comma in French, dot in English")
    func decimalSeparator() {
        let state = ServerState(mode: "normal", server: "running", runner: "ready", model: "qwen", queue: 2,
                                tps: 31.5, error: nil, endpoint: nil)
        let dashboard = Dashboard(state: state, memory: nil)
        #expect(dashboard.tpsText == "31,5 tok/s")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.tpsText } == "31.5 tok/s")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.queueText } == "Queue: 2")
    }

    @Test("pairing code expiry in both languages")
    func pairingExpiry() {
        #expect(PairingFormat.isExpired(expiresAt: 100, now: 100))
        #expect(!PairingFormat.isExpired(expiresAt: 130, now: 100))
        #expect(Copy.$pinnedLanguage.withValue(.en) { PairingFormat.remaining(expiresAt: 100, now: 100) } == "expired")
        #expect(PairingFormat.remaining(expiresAt: 100, now: 100) == "expiré")
        #expect(Copy.$pinnedLanguage.withValue(.en) { PairingFormat.remaining(expiresAt: 130, now: 100) } == "30 s")
    }

    @Test("a pair never has empty text in the table")
    func noEmptyPair() throws {
        let source = try String(contentsOf: Self.copySource, encoding: .utf8)
        #expect(!source.contains("\"\""))
        #expect(source.contains("t(\""))
    }

    private static let copySource = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("Sources/OneKit/Copy.swift")
}

@Suite("Language: no hardcoded French text in OneUI")
struct LanguageLiteralGuardTests {
    /// Accented French letters, forbidden in a string literal of `Sources/OneUI`.
    private static let accents: [Character] = ["é", "è", "ê", "à", "ù", "ç", "â", "î", "ô", "û", "ë", "ï"]

    private static let oneUI = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("Sources/OneUI")

    @Test("no accented string literal outside comments")
    func noAccentedLiteral() throws {
        let files = try FileManager.default.contentsOfDirectory(at: Self.oneUI, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
        #expect(!files.isEmpty)
        var offenders: [String] = []
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            for (number, line) in text.components(separatedBy: "\n").enumerated() {
                // The code before the end-of-line comment; comment lines are ignored.
                let code = line.components(separatedBy: "//").first ?? ""
                for literal in Self.literals(in: code) where literal.contains(where: { Self.accents.contains($0) }) {
                    offenders.append("\(file.lastPathComponent):\(number + 1): \(literal)")
                }
            }
        }
        #expect(offenders.isEmpty, "\(offenders.joined(separator: "\n"))")
    }

    /// Contents of the `"…"` literals on a line, without escapes.
    private static func literals(in code: String) -> [String] {
        var result: [String] = []
        var current: String?
        var escaped = false
        for character in code {
            if current == nil {
                if character == "\"" {
                    current = ""
                }
                continue
            }
            if escaped {
                escaped = false
                current?.append(character)
            } else if character == "\\" {
                escaped = true
            } else if character == "\"" {
                result.append(current ?? "")
                current = nil
            } else {
                current?.append(character)
            }
        }
        return result
    }
}
