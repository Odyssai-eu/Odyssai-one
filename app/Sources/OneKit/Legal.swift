import Foundation

/// App licenses and sources. Pure resolution: file existence goes through `fileExists`, injected for tests.
public enum Legal {
    /// Odyssai-one source repository (AGPL v3 license: the source code must remain accessible).
    public static let sourceURL = URL(string: "https://github.com/Odyssai-eu/Odyssai-one")!

    /// `<resourceURL>/THIRD-PARTY-LICENSES.txt` if it exists; nil outside the bundle or when the file is missing.
    public static func licensesURL(resourceURL: URL?, fileExists: (String) -> Bool) -> URL? {
        guard let resourceURL else {
            return nil
        }
        let url = resourceURL.appendingPathComponent("THIRD-PARTY-LICENSES.txt")
        return fileExists(url.path) ? url : nil
    }
}
