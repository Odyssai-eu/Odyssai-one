import Foundation

/// Mise en forme pure des réglages. Aucun accès réseau ni système.
public enum SettingsFormat {
    /// Nombre fixe de points masquant le début de la clé : la longueur réelle n'apparaît pas.
    private static let mask = String(repeating: "•", count: 12)

    /// « •••••••••••• » suivi des 4 derniers caractères. Une clé de moins de 8 caractères est entièrement masquée.
    /// Une clé vide reste vide : il n'y a alors rien à masquer.
    public static func maskedKey(_ key: String) -> String {
        guard !key.isEmpty else {
            return ""
        }
        guard key.count >= 8 else {
            return mask
        }
        return mask + String(key.suffix(4))
    }

    /// Aide affichée sous l'interrupteur de lancement au démarrage ; nil quand il n'y a rien à dire.
    public static func loginText(_ status: LoginItemStatus) -> String? {
        switch status {
        case .requiresApproval: "À autoriser dans Réglages Système › Général › Ouverture"
        case .unavailable: "Disponible dans l'app installée"
        case .enabled, .disabled: nil
        }
    }
}
