import Foundation

/// Licences et sources de l'app. Résolution pure : l'existence d'un fichier passe par `fileExists`, injecté pour les tests.
public enum Legal {
    /// Dépôt des sources d'Odyssai-one (licence AGPL v3 : le code source doit rester accessible).
    public static let sourceURL = URL(string: "https://github.com/Odyssai-eu/Odyssai-one")!

    /// `<resourceURL>/THIRD-PARTY-LICENSES.txt` s'il existe ; nil hors bundle ou quand le fichier manque.
    public static func licensesURL(resourceURL: URL?, fileExists: (String) -> Bool) -> URL? {
        guard let resourceURL else {
            return nil
        }
        let url = resourceURL.appendingPathComponent("THIRD-PARTY-LICENSES.txt")
        return fileExists(url.path) ? url : nil
    }
}
