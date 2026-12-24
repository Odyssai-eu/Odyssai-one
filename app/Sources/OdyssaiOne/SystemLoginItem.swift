import OneKit
import ServiceManagement

/// Launch at Mac startup, via `SMAppService.mainApp`. Outside a bundle (build binary), the system cannot
/// register anything: the status is `unavailable` and registration throws `LoginItemError.outsideApp`.
struct SystemLoginItem: LoginItem {
    func status() -> LoginItemStatus {
        guard Bundle.main.bundleIdentifier != nil else {
            return .unavailable
        }
        switch SMAppService.mainApp.status {
        case .enabled: return .enabled
        case .notRegistered: return .disabled
        case .requiresApproval: return .requiresApproval
        case .notFound: return .unavailable
        @unknown default: return .unavailable
        }
    }

    func setEnabled(_ enabled: Bool) throws {
        guard Bundle.main.bundleIdentifier != nil else {
            throw LoginItemError.outsideApp
        }
        if enabled {
            try SMAppService.mainApp.register()
        } else {
            try SMAppService.mainApp.unregister()
        }
    }
}
