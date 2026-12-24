import Foundation

/// Formatting and parsing of the pairing code. Pure functions.
public enum PairingFormat {
    /// Time remaining before expiry: "9 min 05 s", "42 s", or "expired" (zero or negative).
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

    /// True when less than one whole second remains before expiry. Does not depend on the language.
    public static func isExpired(expiresAt: Double, now: Double) -> Bool {
        Int((expiresAt - now).rounded(.down)) <= 0
    }

    /// Code grouped by four: "1234 5678". A code that does not have eight characters is returned as is.
    public static func grouped(_ code: String) -> String {
        let characters = Array(code)
        guard characters.count == 8 else {
            return code
        }
        return String(characters[0..<4]) + " " + String(characters[4..<8])
    }

    /// Entered code, cleaned of spaces and dashes. `nil` if it is not exactly eight digits.
    public static func normalize(_ input: String) -> String? {
        let cleaned = input.filter { !$0.isWhitespace && $0 != "-" }
        guard cleaned.count == 8, cleaned.allSatisfy({ ("0"..."9").contains($0) }) else {
            return nil
        }
        return cleaned
    }
}
