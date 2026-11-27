import Testing
import OneKit

@Suite("AppVersion.display")
struct AppVersionTests {
    @Test("version courte et build")
    func fullDictionary() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "42",
        ]
        #expect(AppVersion.display(info: info) == "0.1.0 (42)")
    }

    @Test("sans CFBundleVersion")
    func missingBuild() {
        let info: [String: Any] = ["CFBundleShortVersionString": "0.1.0"]
        #expect(AppVersion.display(info: info) == "0.1.0")
    }

    @Test("CFBundleVersion vide")
    func emptyBuild() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "",
        ]
        #expect(AppVersion.display(info: info) == "0.1.0")
    }

    @Test("dictionnaire vide")
    func emptyDictionary() {
        #expect(AppVersion.display(info: [:]) == "dev")
    }

    @Test("dictionnaire nil")
    func nilDictionary() {
        #expect(AppVersion.display(info: nil) == "dev")
    }

    @Test("version courte vide")
    func emptyShortVersion() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": "",
            "CFBundleVersion": "42",
        ]
        #expect(AppVersion.display(info: info) == "dev")
    }

    @Test("version courte qui n'est pas une chaîne")
    func nonStringShortVersion() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": 1,
            "CFBundleVersion": "42",
        ]
        #expect(AppVersion.display(info: info) == "dev")
    }
}
