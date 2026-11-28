import Foundation
import Testing
import OneKit

@Suite("Legal")
struct LegalTests {
    private let resources = URL(fileURLWithPath: "/Applications/Odyssai-one.app/Contents/Resources")

    @Test("fichier de licences présent : son URL")
    func licensesPresent() {
        let expected = resources.appendingPathComponent("THIRD-PARTY-LICENSES.txt")
        let url = Legal.licensesURL(resourceURL: resources, fileExists: { $0 == expected.path })
        #expect(url == expected)
    }

    @Test("fichier de licences absent : nil")
    func licensesAbsent() {
        let url = Legal.licensesURL(resourceURL: resources, fileExists: { _ in false })
        #expect(url == nil)
    }

    @Test("resourceURL nil : nil, sans interroger le disque")
    func nilResourceURL() {
        var asked = false
        let url = Legal.licensesURL(resourceURL: nil, fileExists: { _ in
            asked = true
            return true
        })
        #expect(url == nil)
        #expect(asked == false)
    }

    @Test("le dépôt source pointe sur Odyssai-one")
    func sourceURL() {
        #expect(Legal.sourceURL.absoluteString == "https://github.com/Odyssai-eu/Odyssai-one")
    }
}
