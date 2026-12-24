import Foundation
import Observation

/// Interface language choice, as presented by the "Language" setting.
/// `system` follows the list of macOS preferred languages; `fr` and `en` override it.
public enum Language: String, CaseIterable, Sendable {
    case system, fr, en

    /// Effective language for a choice: `fr` or `en`, never `system`.
    /// `system` resolves to `fr` only if the first preferred language starts with "fr"; otherwise `en`.
    public static func resolve(_ choice: Language, preferred: [String]) -> Language {
        switch choice {
        case .fr, .en:
            return choice
        case .system:
            return preferred.first?.hasPrefix("fr") == true ? .fr : .en
        }
    }
}

/// The app's language choice, persisted in `UserDefaults`. Observable: views that read it redraw
/// on change. This setting does not touch the engine: no HTTP request.
@MainActor
@Observable
public final class LanguageStore {
    /// `UserDefaults` key for the choice. A single one, for the whole app.
    public static let defaultsKey = "interfaceLanguage"

    /// The user's choice; `system` until something has been chosen.
    public private(set) var choice: Language

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let preferredLanguages: @Sendable () -> [String]
    @ObservationIgnored private let apply: @Sendable (Language) -> Void

    /// `apply` receives the effective language (`fr` or `en`) on every change and at startup: the app wires `Copy` there.
    public init(
        defaults: UserDefaults = .standard,
        preferredLanguages: @escaping @Sendable () -> [String] = { Locale.preferredLanguages },
        apply: @escaping @Sendable (Language) -> Void
    ) {
        self.defaults = defaults
        self.preferredLanguages = preferredLanguages
        self.apply = apply
        let stored = defaults.string(forKey: Self.defaultsKey)
        choice = stored.flatMap(Language.init(rawValue:)) ?? .system
        apply(Language.resolve(choice, preferred: preferredLanguages()))
    }

    /// Effective language, `fr` or `en`.
    public var resolved: Language {
        Language.resolve(choice, preferred: preferredLanguages())
    }

    /// Saves the choice, applies it immediately and keeps it for the next launch.
    public func setChoice(_ newChoice: Language) {
        choice = newChoice
        defaults.set(newChoice.rawValue, forKey: Self.defaultsKey)
        apply(resolved)
    }
}
