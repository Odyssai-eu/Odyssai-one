public enum AppVersion {
    /// "0.1.0 (42)" à partir d'un dictionnaire Info.plist ; "dev" si la version courte manque.
    public static func display(info: [String: Any]?) -> String {
        guard let short = nonEmptyString(info?["CFBundleShortVersionString"]) else {
            return "dev"
        }
        guard let build = nonEmptyString(info?["CFBundleVersion"]) else {
            return short
        }
        return "\(short) (\(build))"
    }

    /// Une valeur utilisable est une chaîne non vide ; tout autre type est traité comme absent.
    private static func nonEmptyString(_ value: Any?) -> String? {
        guard let string = value as? String, !string.isEmpty else {
            return nil
        }
        return string
    }
}
