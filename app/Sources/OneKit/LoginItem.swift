import Foundation

/// Launch at Mac startup status, as reported by the system.
public enum LoginItemStatus: Sendable, Equatable {
    case enabled
    case disabled
    /// Registered, but needs approval in System Settings.
    case requiresApproval
    /// Not available: outside the installed app, or app not found by the system.
    case unavailable
}

/// Error from the launch at startup setting.
public enum LoginItemError: Error, LocalizedError, Sendable, Equatable {
    /// Launched outside the bundle (`swift run`, build binary): the system refuses registration.
    case outsideApp

    public var errorDescription: String? {
        switch self {
        case .outsideApp: Copy.availableOnlyInInstalledApp
        }
    }
}

/// Launch at Mac startup. The real implementation wraps `SMAppService` and lives in the
/// `OdyssaiOne` target; `OneKit` only knows this contract.
public protocol LoginItem: Sendable {
    func status() -> LoginItemStatus
    func setEnabled(_ enabled: Bool) throws
}
