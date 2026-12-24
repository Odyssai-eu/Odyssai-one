import Foundation

/// Pure formatting of settings. No network or system access.
public enum SettingsFormat {
    /// Fixed number of dots masking the start of the key: the real length does not show.
    private static let mask = String(repeating: "•", count: 12)

    /// "••••••••••••" followed by the last 4 characters. A key shorter than 8 characters is fully masked.
    /// An empty key stays empty: there is then nothing to mask.
    public static func maskedKey(_ key: String) -> String {
        guard !key.isEmpty else {
            return ""
        }
        guard key.count >= 8 else {
            return mask
        }
        return mask + String(key.suffix(4))
    }

    /// Help text shown under the launch-at-login toggle; nil when there is nothing to say.
    public static func loginText(_ status: LoginItemStatus) -> String? {
        switch status {
        case .requiresApproval: Copy.loginNeedsApproval
        case .unavailable: Copy.availableInInstalledApp
        case .enabled, .disabled: nil
        }
    }
}
