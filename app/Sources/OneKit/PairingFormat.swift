import Foundation

/// Mise en forme et lecture du code d'appairage. Fonctions pures.
public enum PairingFormat {
    /// Temps restant avant l'expiration : « 9 min 05 s », « 42 s », ou « expiré » (zéro ou négatif).
    public static func remaining(expiresAt: Double, now: Double) -> String {
        guard !isExpired(expiresAt: expiresAt, now: now) else {
            return Copy.expired
        }
        let seconds = Int((expiresAt - now).rounded(.down))
        if seconds < 60 {
            return "\(seconds) s"
        }
        let minutes = seconds / 60
        let rest = seconds % 60
        return "\(minutes) min \(rest < 10 ? "0" : "")\(rest) s"
    }

    /// Vrai quand il ne reste plus une seconde entière avant l'expiration. Ne dépend pas de la langue.
    public static func isExpired(expiresAt: Double, now: Double) -> Bool {
        Int((expiresAt - now).rounded(.down)) <= 0
    }

    /// Code groupé par quatre : « 1234 5678 ». Un code qui n'a pas huit caractères est rendu tel quel.
    public static func grouped(_ code: String) -> String {
        let characters = Array(code)
        guard characters.count == 8 else {
            return code
        }
        return String(characters[0..<4]) + " " + String(characters[4..<8])
    }

    /// Code saisi, nettoyé des espaces et tirets. `nil` s'il ne fait pas exactement huit chiffres.
    public static func normalize(_ input: String) -> String? {
        let cleaned = input.filter { !$0.isWhitespace && $0 != "-" }
        guard cleaned.count == 8, cleaned.allSatisfy({ ("0"..."9").contains($0) }) else {
            return nil
        }
        return cleaned
    }
}
