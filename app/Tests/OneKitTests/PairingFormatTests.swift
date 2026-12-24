import Testing
import OneKit

@Suite("Pairing code format")
struct PairingFormatTests {
    @Test("remaining time: minutes and seconds, seconds only, expired")
    func remaining() {
        #expect(PairingFormat.remaining(expiresAt: 605, now: 0) == "10 min 05 s")
        #expect(PairingFormat.remaining(expiresAt: 42, now: 0) == "42 s")
        #expect(PairingFormat.remaining(expiresAt: 600, now: 0) == "10 min 00 s")
        #expect(PairingFormat.remaining(expiresAt: 0, now: 0) == "expiré")
        #expect(PairingFormat.remaining(expiresAt: 10, now: 25) == "expiré")
    }

    @Test("remaining time: a fraction of a second is not counted")
    func remainingFraction() {
        #expect(PairingFormat.remaining(expiresAt: 0.5, now: 0) == "expiré")
        #expect(PairingFormat.remaining(expiresAt: 42.9, now: 0) == "42 s")
    }

    @Test("grouping: four and four")
    func grouped() {
        #expect(PairingFormat.grouped("12345678") == "1234 5678")
        #expect(PairingFormat.grouped("1234") == "1234")
    }

    @Test("normalization: spaces and hyphens removed")
    func normalize() {
        #expect(PairingFormat.normalize("1234 5678") == "12345678")
        #expect(PairingFormat.normalize("1234-5678") == "12345678")
        #expect(PairingFormat.normalize(" 1234-5678 ") == "12345678")
        #expect(PairingFormat.normalize("12345678") == "12345678")
    }

    @Test("normalization rejects anything that is not exactly eight digits")
    func normalizeRejects() {
        #expect(PairingFormat.normalize("1234567") == nil)
        #expect(PairingFormat.normalize("123456789") == nil)
        #expect(PairingFormat.normalize("1234abcd") == nil)
        #expect(PairingFormat.normalize("1234 567x") == nil)
        #expect(PairingFormat.normalize("") == nil)
    }
}
