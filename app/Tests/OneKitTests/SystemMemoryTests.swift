import Foundation
import Testing
import OneKit

@Suite("SystemMemory")
struct SystemMemoryTests {
    @Test("used : (actives + câblées + compressées) x taille de page")
    func usedFormula() {
        #expect(SystemMemory.used(active: 2, wired: 3, compressed: 4, pageSize: 16384) == 9 * 16384)
    }

    @Test("used sans aucune page")
    func usedZero() {
        #expect(SystemMemory.used(active: 0, wired: 0, compressed: 0, pageSize: 16384) == 0)
    }

    @Test("current rend une valeur cohérente")
    func currentIsPlausible() throws {
        let memory = try #require(SystemMemory.current())
        #expect(memory.totalBytes == ProcessInfo.processInfo.physicalMemory)
        #expect(memory.usedBytes > 0)
        #expect(memory.usedBytes <= memory.totalBytes)
    }
}
