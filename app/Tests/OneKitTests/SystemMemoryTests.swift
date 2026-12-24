import Foundation
import Testing
import OneKit

@Suite("SystemMemory")
struct SystemMemoryTests {
    @Test("used: (active + wired + compressed) x page size")
    func usedFormula() {
        #expect(SystemMemory.used(active: 2, wired: 3, compressed: 4, pageSize: 16384) == 9 * 16384)
    }

    @Test("used with no pages at all")
    func usedZero() {
        #expect(SystemMemory.used(active: 0, wired: 0, compressed: 0, pageSize: 16384) == 0)
    }

    @Test("current returns a consistent value")
    func currentIsPlausible() throws {
        let memory = try #require(SystemMemory.current())
        #expect(memory.totalBytes == ProcessInfo.processInfo.physicalMemory)
        #expect(memory.usedBytes > 0)
        #expect(memory.usedBytes <= memory.totalBytes)
    }
}
