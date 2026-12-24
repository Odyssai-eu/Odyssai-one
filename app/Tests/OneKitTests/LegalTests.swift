import Foundation
import Testing
import OneKit

@Suite("Legal")
struct LegalTests {
    private let resources = URL(fileURLWithPath: "/Applications/Odyssai-one.app/Contents/Resources")

    @Test("licenses file present: its URL")
    func licensesPresent() {
        let expected = resources.appendingPathComponent("THIRD-PARTY-LICENSES.txt")
        let url = Legal.licensesURL(resourceURL: resources, fileExists: { $0 == expected.path })
        #expect(url == expected)
    }

    @Test("licenses file absent: nil")
    func licensesAbsent() {
        let url = Legal.licensesURL(resourceURL: resources, fileExists: { _ in false })
        #expect(url == nil)
    }

    @Test("resourceURL nil: nil, without querying the disk")
    func nilResourceURL() {
        var asked = false
        let url = Legal.licensesURL(resourceURL: nil, fileExists: { _ in
            asked = true
            return true
        })
        #expect(url == nil)
        #expect(asked == false)
    }

    @Test("the source repository points to Odyssai-one")
    func sourceURL() {
        #expect(Legal.sourceURL.absoluteString == "https://github.com/Odyssai-eu/Odyssai-one")
    }
}
