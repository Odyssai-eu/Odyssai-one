import Testing
@testable import OneKit

@Suite("Réglages : mise en forme pure")
struct SettingsFormatTests {
    private static let mask = "••••••••••••"

    @Test("clé longue : douze points puis les quatre derniers caractères")
    func longKey() {
        #expect(SettingsFormat.maskedKey("odsk_9f3b2c1e7a5d4f80b6e2c9a1d3f57b48") == Self.mask + "7b48")
    }

    @Test("clé de sept caractères : entièrement masquée, aucun caractère visible")
    func sevenCharacterKey() {
        #expect(SettingsFormat.maskedKey("abcdefg") == Self.mask)
    }

    @Test("clé de huit caractères : les quatre derniers restent visibles")
    func eightCharacterKey() {
        #expect(SettingsFormat.maskedKey("abcdefgh") == Self.mask + "efgh")
    }

    @Test("clé vide : rien à masquer")
    func emptyKey() {
        #expect(SettingsFormat.maskedKey("") == "")
    }

    @Test("texte du lancement au démarrage : seulement pour approbation et indisponibilité")
    func loginText() {
        #expect(SettingsFormat.loginText(.requiresApproval) == "À autoriser dans Réglages Système › Général › Ouverture")
        #expect(SettingsFormat.loginText(.unavailable) == "Disponible dans l'app installée")
        #expect(SettingsFormat.loginText(.enabled) == nil)
        #expect(SettingsFormat.loginText(.disabled) == nil)
    }

    @Test("erreur hors app : libellé lisible")
    func outsideAppMessage() {
        #expect(LoginItemError.outsideApp.localizedDescription == "Disponible seulement dans l'app installée")
    }
}
