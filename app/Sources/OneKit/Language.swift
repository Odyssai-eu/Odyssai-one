import Foundation
import Observation

/// Choix de langue de l'interface, tel que le réglage « Langue » le présente.
/// `system` suit la liste des langues préférées de macOS ; `fr` et `en` s'imposent.
public enum Language: String, CaseIterable, Sendable {
    case system, fr, en

    /// Langue effective d'un choix : `fr` ou `en`, jamais `system`.
    /// `system` vaut `fr` seulement si la première langue préférée commence par « fr » ; sinon `en`.
    public static func resolve(_ choice: Language, preferred: [String]) -> Language {
        switch choice {
        case .fr, .en:
            return choice
        case .system:
            return preferred.first?.hasPrefix("fr") == true ? .fr : .en
        }
    }
}

/// Choix de langue de l'app, persisté dans `UserDefaults`. Observable : les vues qui le lisent se redessinent
/// au changement. Ce réglage ne touche pas au moteur : aucune requête HTTP.
@MainActor
@Observable
public final class LanguageStore {
    /// Clé `UserDefaults` du choix. Une seule, pour tout l'app.
    public static let defaultsKey = "interfaceLanguage"

    /// Choix de l'utilisateur ; `system` tant que rien n'a été choisi.
    public private(set) var choice: Language

    @ObservationIgnored private let defaults: UserDefaults
    @ObservationIgnored private let preferredLanguages: @Sendable () -> [String]
    @ObservationIgnored private let apply: @Sendable (Language) -> Void

    /// `apply` reçoit la langue effective (`fr` ou `en`) à chaque changement et au démarrage : l'app y branche `Copy`.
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

    /// Langue effective, `fr` ou `en`.
    public var resolved: Language {
        Language.resolve(choice, preferred: preferredLanguages())
    }

    /// Enregistre le choix, l'applique tout de suite et le garde pour le lancement suivant.
    public func setChoice(_ newChoice: Language) {
        choice = newChoice
        defaults.set(newChoice.rawValue, forKey: Self.defaultsKey)
        apply(resolved)
    }
}
