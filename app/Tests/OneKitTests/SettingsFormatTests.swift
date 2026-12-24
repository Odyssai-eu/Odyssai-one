import Testing
@testable import OneKit

@Suite("Settings: pure formatting")
struct SettingsFormatTests {
    private static let mask = "••••••••••••"

    @Test("long key: twelve dots then the last four characters")
    func longKey() {
        #expect(SettingsFormat.maskedKey("odsk_9f3b2c1e7a5d4f80b6e2c9a1d3f57b48") == Self.mask + "7b48")
    }

    @Test("seven-character key: fully masked, no visible character")
    func sevenCharacterKey() {
        #expect(SettingsFormat.maskedKey("abcdefg") == Self.mask)
    }

    @Test("eight-character key: the last four remain visible")
    func eightCharacterKey() {
        #expect(SettingsFormat.maskedKey("abcdefgh") == Self.mask + "efgh")
    }

    @Test("empty key: nothing to mask")
    func emptyKey() {
        #expect(SettingsFormat.maskedKey("") == "")
    }

    @Test("launch at startup text: only for approval and unavailability")
    func loginText() {
        #expect(SettingsFormat.loginText(.requiresApproval) == "À autoriser dans Réglages Système › Général › Ouverture")
        #expect(SettingsFormat.loginText(.unavailable) == "Disponible dans l'app installée")
        #expect(SettingsFormat.loginText(.enabled) == nil)
        #expect(SettingsFormat.loginText(.disabled) == nil)
    }

    @Test("error outside app: readable label")
    func outsideAppMessage() {
        #expect(LoginItemError.outsideApp.localizedDescription == "Disponible seulement dans l'app installée")
    }
}
