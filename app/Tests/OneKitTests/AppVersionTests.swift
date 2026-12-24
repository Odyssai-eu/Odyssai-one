import Testing
import OneKit

@Suite("AppVersion.display")
struct AppVersionTests {
    @Test("short version and build")
    func fullDictionary() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "42",
        ]
        #expect(AppVersion.display(info: info) == "0.1.0 (42)")
    }

    @Test("without CFBundleVersion")
    func missingBuild() {
        let info: [String: Any] = ["CFBundleShortVersionString": "0.1.0"]
        #expect(AppVersion.display(info: info) == "0.1.0")
    }

    @Test("empty CFBundleVersion")
    func emptyBuild() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": "0.1.0",
            "CFBundleVersion": "",
        ]
        #expect(AppVersion.display(info: info) == "0.1.0")
    }

    @Test("empty dictionary")
    func emptyDictionary() {
        #expect(AppVersion.display(info: [:]) == "dev")
    }

    @Test("nil dictionary")
    func nilDictionary() {
        #expect(AppVersion.display(info: nil) == "dev")
    }

    @Test("empty short version")
    func emptyShortVersion() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": "",
            "CFBundleVersion": "42",
        ]
        #expect(AppVersion.display(info: info) == "dev")
    }

    @Test("short version that is not a string")
    func nonStringShortVersion() {
        let info: [String: Any] = [
            "CFBundleShortVersionString": 1,
            "CFBundleVersion": "42",
        ]
        #expect(AppVersion.display(info: info) == "dev")
    }
}
