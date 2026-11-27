import Darwin
import Foundation

/// Mémoire d'une machine : octets utilisés et octets physiques totaux.
public struct MemoryUsage: Sendable, Equatable {
    public var usedBytes: UInt64
    public var totalBytes: UInt64

    public init(usedBytes: UInt64, totalBytes: UInt64) {
        self.usedBytes = usedBytes
        self.totalBytes = totalBytes
    }
}

public enum SystemMemory {
    /// Mémoire courante. Utilisée = pages actives + câblées + compressées. Rend nil si l'appel système échoue.
    public static func current() -> MemoryUsage? {
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout<vm_statistics64_data_t>.stride / MemoryLayout<integer_t>.stride)
        let result = withUnsafeMutablePointer(to: &stats) { pointer in
            pointer.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { reboundPointer in
                host_statistics64(mach_host_self(), HOST_VM_INFO64, reboundPointer, &count)
            }
        }
        guard result == KERN_SUCCESS else {
            return nil
        }
        let pageSize = UInt64(sysconf(Int32(_SC_PAGESIZE)))
        let total = ProcessInfo.processInfo.physicalMemory
        guard pageSize > 0, total > 0 else {
            return nil
        }
        let used = used(
            active: UInt64(stats.active_count),
            wired: UInt64(stats.wire_count),
            compressed: UInt64(stats.compressor_page_count),
            pageSize: pageSize
        )
        return MemoryUsage(usedBytes: min(used, total), totalBytes: total)
    }

    /// Fonction pure : (pages actives + câblées + compressées) × taille de page.
    public static func used(active: UInt64, wired: UInt64, compressed: UInt64, pageSize: UInt64) -> UInt64 {
        (active + wired + compressed) * pageSize
    }
}
