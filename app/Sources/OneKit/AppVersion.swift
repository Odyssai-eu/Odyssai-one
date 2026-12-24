public enum AppVersion {
    /// "0.1.0 (42)" from an Info.plist dictionary; "dev" if the short version is missing.
    public static func display(info: [String: Any]?) -> String {
        guard let short = nonEmptyString(info?["CFBundleShortVersionString"]) else {
            return "dev"
        }
        guard let build = nonEmptyString(info?["CFBundleVersion"]) else {
            return short
        }
        return "\(short) (\(build))"
    }

    /// A usable value is a non-empty string; any other type is treated as absent.
    private static func nonEmptyString(_ value: Any?) -> String? {
        guard let string = value as? String, !string.isEmpty else {
            return nil
        }
        return string
    }
}
