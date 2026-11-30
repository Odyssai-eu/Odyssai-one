import Foundation
import Testing
@testable import OneKit

/// Choix de langue : résolution de « Système », persistance, et textes dans les deux langues.
/// Les textes français sont ceux par défaut de `Copy` (aucun test ne change la langue de l'app) ; les assertions
/// en anglais fixent la langue de la seule tâche de test, pour ne pas toucher les autres tests en parallèle.
@Suite("Langue : résolution et persistance")
struct LanguageResolutionTests {
    @Test("système : fr si la première langue commence par fr", arguments: [
        (["fr-FR", "en-US"], Language.fr),
        (["fr-CA"], Language.fr),
        (["en-US"], Language.en),
        (["de-DE"], Language.en),
        ([String](), Language.en),
    ])
    func systemResolution(preferred: [String], expected: Language) {
        #expect(Language.resolve(.system, preferred: preferred) == expected)
    }

    @Test("un choix explicite ne dépend pas des langues du système")
    func explicitChoiceWins() {
        #expect(Language.resolve(.en, preferred: ["fr-FR"]) == .en)
        #expect(Language.resolve(.fr, preferred: ["en-US"]) == .fr)
    }
}

@MainActor
@Suite("Langue : réglage persisté")
struct LanguageStoreTests {
    /// Domaine `UserDefaults` propre à chaque test, jamais `.standard`.
    private func makeDefaults() -> (UserDefaults, String) {
        let name = "odyssai-one.tests.language.\(UUID().uuidString)"
        return (UserDefaults(suiteName: name)!, name)
    }

    /// Valeurs reçues par `apply`, lisibles depuis la fermeture (Sendable).
    private final class Applied: @unchecked Sendable {
        var values: [Language] = []
    }

    @Test("valeur par défaut : système, sans rien en mémoire")
    func defaultIsSystem() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        let store = LanguageStore(defaults: defaults, preferredLanguages: { ["en-US"] }, apply: { _ in })
        #expect(store.choice == .system)
        #expect(store.resolved == .en)
    }

    @Test("le choix survit à un nouveau store sur le même domaine")
    func choiceIsPersisted() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        let first = LanguageStore(defaults: defaults, preferredLanguages: { ["en-US"] }, apply: { _ in })
        first.setChoice(.fr)
        let second = LanguageStore(defaults: defaults, preferredLanguages: { ["en-US"] }, apply: { _ in })
        #expect(second.choice == .fr)
        #expect(second.resolved == .fr)
    }

    @Test("un changement est appliqué tout de suite, avec la langue effective")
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

    @Test("une valeur inconnue dans les réglages revient à système")
    func unknownStoredValueFallsBack() {
        let (defaults, name) = makeDefaults()
        defer { defaults.removePersistentDomain(forName: name) }
        defaults.set("klingon", forKey: LanguageStore.defaultsKey)
        let store = LanguageStore(defaults: defaults, apply: { _ in })
        #expect(store.choice == .system)
    }
}

@Suite("Langue : textes dans les deux langues")
struct LanguageTextTests {
    @Test("textes d'état, en français puis en anglais")
    func statusTexts() {
        let state = ServerState(mode: "normal", server: "stopped", runner: "absent", model: nil, queue: 0,
                                tps: nil, error: nil, endpoint: nil)
        let dashboard = Dashboard(state: state, memory: nil)
        #expect(dashboard.statusText == "Service suspendu")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.statusText } == "Service suspended")
        #expect(Copy.$pinnedLanguage.withValue(.en) { Commands.label(for: .unload) } == "Unload")
        #expect(Commands.label(for: .unload) == "Décharger")
    }

    @Test("texte à paramètre : nom du modèle dans la phrase")
    func parametricText() {
        let event = ActivityEvent(seq: 1, ts: 0, kind: "load", detail: ["model": .string("qwen-4b")])
        #expect(ActivityFormat.label(for: event) == "Chargement de qwen-4b")
        #expect(Copy.$pinnedLanguage.withValue(.en) { ActivityFormat.label(for: event) } == "Loading qwen-4b")
    }

    @Test("nombres : virgule en français, point en anglais")
    func decimalSeparator() {
        let state = ServerState(mode: "normal", server: "running", runner: "ready", model: "qwen", queue: 2,
                                tps: 31.5, error: nil, endpoint: nil)
        let dashboard = Dashboard(state: state, memory: nil)
        #expect(dashboard.tpsText == "31,5 tok/s")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.tpsText } == "31.5 tok/s")
        #expect(Copy.$pinnedLanguage.withValue(.en) { dashboard.queueText } == "Queue: 2")
    }

    @Test("expiration du code d'appairage dans les deux langues")
    func pairingExpiry() {
        #expect(PairingFormat.isExpired(expiresAt: 100, now: 100))
        #expect(!PairingFormat.isExpired(expiresAt: 130, now: 100))
        #expect(Copy.$pinnedLanguage.withValue(.en) { PairingFormat.remaining(expiresAt: 100, now: 100) } == "expired")
        #expect(PairingFormat.remaining(expiresAt: 100, now: 100) == "expiré")
        #expect(Copy.$pinnedLanguage.withValue(.en) { PairingFormat.remaining(expiresAt: 130, now: 100) } == "30 s")
    }

    @Test("une paire n'a jamais de texte vide dans la table")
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

@Suite("Langue : aucun texte français en dur dans OneUI")
struct LanguageLiteralGuardTests {
    /// Lettres accentuées du français, interdites dans un littéral de chaîne de `Sources/OneUI`.
    private static let accents: [Character] = ["é", "è", "ê", "à", "ù", "ç", "â", "î", "ô", "û", "ë", "ï"]

    private static let oneUI = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("Sources/OneUI")

    @Test("aucun littéral de chaîne accentué hors commentaires")
    func noAccentedLiteral() throws {
        let files = try FileManager.default.contentsOfDirectory(at: Self.oneUI, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "swift" }
        #expect(!files.isEmpty)
        var offenders: [String] = []
        for file in files {
            let text = try String(contentsOf: file, encoding: .utf8)
            for (number, line) in text.components(separatedBy: "\n").enumerated() {
                // Le code avant le commentaire de fin de ligne ; les lignes de commentaire sont ignorées.
                let code = line.components(separatedBy: "//").first ?? ""
                for literal in Self.literals(in: code) where literal.contains(where: { Self.accents.contains($0) }) {
                    offenders.append("\(file.lastPathComponent):\(number + 1): \(literal)")
                }
            }
        }
        #expect(offenders.isEmpty, "\(offenders.joined(separator: "\n"))")
    }

    /// Contenus des littéraux `"…"` d'une ligne, sans les échappements.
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
