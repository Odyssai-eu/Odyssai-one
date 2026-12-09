import Foundation
import os

/// Table des textes de l'interface. Chaque texte a sa paire (français, anglais) au même endroit ; `t` rend la
/// langue courante. Les textes à paramètre sont des fonctions. Les symboles purs (s, min, tok/s, %, ⌘Q) restent
/// en dur ailleurs : ils sont identiques dans les deux langues.
public enum Copy {
    /// Langue de l'app, écrite par `LanguageStore` et lue à chaque rendu. Protégée par un verrou : lue depuis
    /// n'importe quel fil (formats d'activité, moteur), écrite depuis le menu.
    private static let appLanguage = OSAllocatedUnfairLock(initialState: Language.fr)

    /// Langue fixée pour la tâche courante, prioritaire sur celle de l'app. Réservée aux tests : une tâche de test
    /// qui la fixe ne voit pas les autres tests, même en parallèle.
    @TaskLocal public static var pinnedLanguage: Language?

    /// Langue effective, `fr` ou `en`.
    public static var language: Language {
        if let pinnedLanguage {
            return pinnedLanguage
        }
        return appLanguage.withLock { $0 }
    }

    /// Fixe la langue de l'app. Appelé par `LanguageStore`, jamais par une vue.
    public static func setLanguage(_ language: Language) {
        appLanguage.withLock { $0 = language }
    }

    /// Texte de la langue courante.
    public static func t(_ fr: String, _ en: String) -> String {
        language == .fr ? fr : en
    }

    // MARK: - Commun

    public static var ok: String { t("OK", "OK") }
    public static var cancel: String { t("Annuler", "Cancel") }
    public static var mode: String { t("Mode", "Mode") }
    public static var role: String { t("Rôle", "Role") }
    public static var master: String { t("Master", "Master") }
    public static var replica: String { t("Replica", "Replica") }
    public static var replicas: String { t("Replicas", "Replicas") }
    public static var endpoint: String { t("Endpoint", "Endpoint") }
    public static var throughput: String { t("Débit", "Throughput") }
    public static var queue: String { t("File", "Queue") }
    public static var model: String { t("Modèle", "Model") }
    public static var drafter: String { t("Drafter", "Drafter") }
    public static var draftOK: String { t("DRAFT OK", "DRAFT OK") }
    public static var ram: String { t("RAM", "RAM") }
    public static var code: String { t("Code", "Code") }
    public static var copyEndpoint: String { t("Copier l'endpoint", "Copy endpoint") }
    public static var copyValue: String { t("Copier la valeur", "Copy value") }
    public static var copyKey: String { t("Copier la clé", "Copy key") }
    public static var loading: String { t("Chargement…", "Loading…") }
    public static var error: String { t("Erreur", "Error") }
    public static var expired: String { t("expiré", "expired") }
    public static var ready: String { t("Prêt", "Ready") }
    public static var suspended: String { t("Service suspendu", "Service suspended") }
    /// Unité de taille, en gibioctets et en décimal : « Go », « GB ».
    public static var gigabyte: String { t("Go", "GB") }
    /// Unité de taille inférieure : « Mo », « MB ».
    public static var megabyte: String { t("Mo", "MB") }
    /// Séparateur décimal des nombres affichés : « 31,5 » ou « 31.5 ».
    public static var decimalSeparator: String { t(",", ".") }

    // MARK: - Moteur et état

    public static var engineUnreachable: String { t("Moteur injoignable", "Engine unreachable") }
    public static var noModel: String { t("Aucun modèle", "No model") }
    public static var noModelLowercase: String { t("aucun modèle", "no model") }
    public static var busy: String { t("En cours de génération", "Generating") }
    public static var modeNormal: String { t("Normal", "Normal") }
    public static var modeReplica: String { t("Replica", "Replica") }
    public static var modeDecision: String { t("Décision", "Decision") }
    public static var engineStopped: String { t("Arrêté", "Stopped") }
    public static var engineStarting: String { t("Démarrage…", "Starting…") }
    public static var engineRunning: String { t("En service", "Running") }
    public static var engineRestarting: String { t("Redémarrage…", "Restarting…") }
    public static var engineFailed: String { t("En panne", "Failed") }
    public static var stoppedWithoutMessage: String {
        t("Le serveur s'est arrêté sans message d'erreur.", "The engine stopped without an error message.")
    }
    public static var engineDidNotRestart: String {
        t("Le moteur ne répond pas après le redémarrage", "The engine does not respond after restart")
    }
    public static var restartEngine: String { t("Relancer le serveur", "Restart engine") }
    public static var restart: String { t("Redémarrer", "Restart") }
    public static var restartNeeded: String { t("Redémarrage du moteur nécessaire", "Engine restart required") }
    public static var noActivity: String { t("Aucune activité", "No activity") }
    public static var activity: String { t("Activité", "Activity") }
    public static var unknownState: String { t("État inconnu", "Unknown state") }

    public static func queueText(_ value: String) -> String {
        t("File : \(value)", "Queue: \(value)")
    }

    public static func engineNotFound(_ what: String) -> String {
        t("Moteur introuvable : \(what)", "Engine not found: \(what)")
    }

    public static func couldNotStart(_ reason: String) -> String {
        t("Impossible de lancer le serveur : \(reason)", "Could not start the engine: \(reason)")
    }

    public static func httpError(_ status: Int) -> String {
        t("Erreur HTTP \(status)", "HTTP error \(status)")
    }

    public static func errorWith(_ message: String) -> String {
        t("Erreur : \(message)", "Error: \(message)")
    }

    // MARK: - Tableau de bord

    public static var sectionOverview: String { t("Vue d'ensemble", "Overview") }
    public static var sectionModels: String { t("Modèles", "Models") }
    public static var sectionCluster: String { t("Grappe", "Cluster") }
    public static var sectionSettings: String { t("Réglages", "Settings") }
    public static var settingsUnavailable: String {
        t("Réglages indisponibles : le moteur n'a pas encore répondu.",
          "Settings unavailable: the engine has not responded yet.")
    }
    public static var commandStart: String { t("Reprendre", "Resume") }
    public static var commandStop: String { t("Suspendre", "Suspend") }
    public static var commandUnload: String { t("Décharger", "Unload") }
    public static var quitApp: String { t("Quitter Odyssai-one", "Quit Odyssai-one") }
    public static var openDashboard: String { t("Tableau de bord…", "Dashboard…") }
    public static var serverMode: String { t("Mode du serveur", "Server mode") }
    public static var unloadToChangeMode: String {
        t("Déchargez le modèle pour changer de mode", "Unload the model to change mode")
    }
    public static var unloadToChangeRole: String {
        t("Déchargez le modèle pour changer de rôle.", "Unload the model to change role.")
    }
    public static var unloadToChangeSetting: String {
        t("Déchargez le modèle pour changer ce réglage.", "Unload the model to change this setting.")
    }

    // MARK: - Modèles

    public static var searchModels: String { t("Rechercher un modèle", "Search models") }
    public static var noResults: String { t("Aucun résultat", "No results") }
    public static var noModelInFolder: String { t("Aucun modèle dans ce dossier.", "No models in this folder.") }
    public static var unknownFolder: String { t("Dossier inconnu", "Unknown folder") }
    public static var openFolder: String { t("Ouvrir le dossier", "Open folder") }
    public static var untrustedCode: String { t("Contient du code non approuvé", "Contains unreviewed code") }
    public static var loaded: String { t("Chargé", "Loaded") }
    public static var load: String { t("Charger", "Load") }
    public static var loadAnyway: String { t("Charger quand même", "Load anyway") }
    public static var modelHasCode: String { t("Ce modèle contient du code", "This model contains code") }
    public static var modelHasCodeDetail: String {
        t("Charger ce modèle exécute du code Python fourni avec lui. Fichiers :",
          "Loading this model runs the Python code it ships with. Files:")
    }

    public static func modelTooLarge(_ size: String, _ ram: String) -> String {
        t("Modèle trop gros pour ce Mac : \(size) pour \(ram) de RAM",
          "Model too large for this Mac: \(size) for \(ram) of RAM")
    }

    public static func loadingModel(_ name: String) -> String {
        t("Chargement de \(name)", "Loading \(name)")
    }

    public static var loadingModelGeneric: String { t("Chargement du modèle", "Loading model") }

    public static func modelReady(_ name: String) -> String {
        t("\(name) prêt", "\(name) ready")
    }

    public static var modelReadyGeneric: String { t("Modèle prêt", "Model ready") }

    public static func unloadingModel(_ name: String) -> String {
        t("Déchargement de \(name)", "Unloading \(name)")
    }

    public static var unloadingGeneric: String { t("Déchargement", "Unloading") }

    // MARK: - Embeddings

    /// Le modèle d'embeddings, à côté du modèle de chat : carte, ligne du menu, étiquette des modèles.
    public static var embeddings: String { t("Embeddings", "Embeddings") }
    public static var state: String { t("État", "State") }

    // MARK: - Activité

    public static var request: String { t("Requête", "Request") }
    public static var requestCancelled: String { t("Requête annulée", "Request cancelled") }
    public static var response: String { t("Réponse", "Response") }
    public static var cancelling: String { t("Annulation", "Cancelling") }
    public static var serviceResumed: String { t("Service repris", "Service resumed") }
    public static var boolTrue: String { t("vrai", "true") }
    public static var boolFalse: String { t("faux", "false") }

    public static func responseWith(_ details: String) -> String {
        t("Réponse : \(details)", "Response: \(details)")
    }

    public static func errorDetail(_ message: String) -> String {
        t("Erreur : \(message)", "Error: \(message)")
    }

    // MARK: - Activité en direct

    public static var journal: String { t("Journal", "Log") }
    public static var liveRunning: String { t("En cours", "Running") }
    public static var liveWaiting: String { t("En file", "Waiting") }
    public static var livePrefill: String { t("Préremplissage", "Prefill") }
    public static var liveGeneration: String { t("Génération", "Generation") }
    /// Séparateur de milliers : espace fine insécable en français, virgule en anglais.
    public static var thousandsSeparator: String { t("\u{202F}", ",") }

    /// « En cours · 3 requêtes » ; au singulier, « 1 requête ».
    public static func runningRequests(_ count: Int) -> String {
        t("En cours · \(count) \(count == 1 ? "requête" : "requêtes")",
          "Running · \(count) \(count == 1 ? "request" : "requests")")
    }

    /// « 1 240 / 3 000 jetons », les nombres déjà groupés.
    public static func prefillValue(_ done: String, _ total: String) -> String {
        t("\(done) / \(total) jetons", "\(done) / \(total) tokens")
    }

    /// « 412 jetons » ; au singulier, « 1 jeton ». `text` est le nombre déjà groupé.
    public static func generatedTokens(_ count: Int, _ text: String) -> String {
        if count == 1 {
            return t("\(text) jeton", "\(text) token")
        }
        return t("\(text) jetons", "\(text) tokens")
    }

    /// « 3 requêtes dans la grappe » ; au singulier, « 1 requête dans la grappe ».
    public static func requestsInCluster(_ count: Int) -> String {
        if count == 1 {
            return t("1 requête dans la grappe", "1 request in the cluster")
        }
        return t("\(count) requêtes dans la grappe", "\(count) requests in the cluster")
    }

    // MARK: - Grappe

    public static var replicaNone: String { t("Aucun replica", "No replica") }
    public static var replicaVerifying: String { t("Vérification…", "Verifying…") }
    public static var replicaSyncing: String { t("Synchronisation…", "Syncing…") }
    public static var replicaWaiting: String { t("En attente", "Waiting") }
    public static var replicaUnreachable: String { t("Injoignable", "Unreachable") }
    public static var mastersFound: String { t("Masters découverts", "Masters found") }
    public static var noMasterFound: String { t("Aucun master trouvé sur le réseau", "No master found on the network") }
    public static var join: String { t("Rejoindre", "Join") }
    public static var leaveCluster: String { t("Quitter la grappe", "Leave cluster") }
    public static var leaveClusterQuestion: String { t("Quitter la grappe ?", "Leave the cluster?") }
    public static var leaveClusterDetail: String {
        t("Ce Mac ne fera plus partie de la grappe.", "This Mac will no longer be part of the cluster.")
    }
    public static var pairingCode: String { t("Code d'appairage", "Pairing code") }
    public static var newCode: String { t("Nouveau code", "New code") }
    public static var codeExpired: String { t("Code expiré", "Code expired") }
    public static var codeDigits: String { t("Le code comporte 8 chiffres", "The code must have 8 digits") }
    public static var clusterLoading: String { t("Chargement de la grappe…", "Loading cluster…") }
    public static var replicaModeOff: String { t("Le mode Replica n'est pas actif.", "Replica mode is not active.") }
    public static var enableReplicaMode: String { t("Activer le mode Replica", "Turn on Replica mode") }
    public static var replicaModeTitle: String { t("Passer en mode replica ?", "Switch to replica mode?") }
    public static var replicaModeMessage: String {
        t("Ce Mac sera joignable par les autres Macs de votre réseau local. Une clé d'API protège l'accès. Le moteur va redémarrer.",
          "This Mac will be reachable by other Macs on your local network. An API key protects access. The engine will restart.")
    }
    public static var activate: String { t("Activer", "Turn on") }

    public static func clusterName(_ name: String) -> String {
        t("Grappe \(name)", "Cluster \(name)")
    }

    public static func codeValidFor(_ remaining: String) -> String {
        t("valable encore \(remaining)", "valid for \(remaining)")
    }

    public static func syncPercent(_ percent: Int) -> String {
        t("Synchronisation \(percent) %", "Syncing \(percent) %")
    }

    public static func replicaQueue(_ queue: Int) -> String {
        t("File \(queue)", "Queue \(queue)")
    }

    public static var errModelTooLarge: String { t("modèle trop gros pour ce Mac", "model too large for this Mac") }
    public static var errModelNotShareable: String {
        t("modèle hors du dossier partagé du master", "model outside the master's shared folder")
    }
    public static var errReplicaUnreachable: String { t("replica injoignable", "replica unreachable") }
    public static var errLoadTimeout: String { t("chargement trop long", "loading took too long") }
    public static var errNotEnoughDisk: String { t("espace disque insuffisant", "not enough disk space") }

    // MARK: - Réglages

    public static var languageTitle: String { t("Langue", "Language") }
    public static var languageSystem: String { t("Système", "System") }
    public static var languageFrench: String { t("Français", "Français") }
    public static var languageEnglish: String { t("English", "English") }
    public static var reloadLastModel: String { t("Recharger le dernier modèle", "Reload the last model on start") }
    public static var continuousBatch: String { t("Lot continu", "Continuous batching") }
    public static var batchHelp: String {
        t("Sert plusieurs requêtes à la fois. Le drafter est ignoré.", "Serves several requests at once. The drafter is ignored.")
    }
    public static var publishOnNetwork: String { t("Publier sur le réseau local", "Publish on the local network") }
    public static var publishHelp: String {
        t("Les autres appareils du réseau pourront utiliser ce Mac.", "Other devices on the network will be able to use this Mac.")
    }
    public static var publishedWithoutKey: String {
        t("Publié sans clé : toute machine du réseau local peut utiliser l'API.",
          "Published without a key: any device on the local network can use the API.")
    }
    public static var launchAtLogin: String { t("Lancer au démarrage du Mac", "Open at login") }
    public static var loginNeedsApproval: String {
        t("À autoriser dans Réglages Système › Général › Ouverture", "Allow in System Settings › General › Login Items")
    }
    public static var availableInInstalledApp: String {
        t("Disponible dans l'app installée", "Available in the installed app")
    }
    public static var availableOnlyInInstalledApp: String {
        t("Disponible seulement dans l'app installée", "Available only in the installed app")
    }
    public static var modelsFolder: String { t("Dossier des modèles", "Models folder") }
    public static var notSet: String { t("Non défini", "Not set") }
    public static var choose: String { t("Choisir…", "Choose…") }
    public static var choosePanel: String { t("Choisir", "Choose") }
    public static var choosePanelMessage: String {
        t("Choisissez le dossier qui contient les modèles.", "Choose the folder that contains the models.")
    }
    public static var apiKey: String { t("Clé d'API", "API key") }
    public static var noKey: String { t("Aucune clé", "No key") }
    public static var hideKey: String { t("Masquer la clé", "Hide key") }
    public static var showKey: String { t("Afficher la clé", "Show key") }
    public static var renewKeyTitle: String { t("Renouveler la clé d'API ?", "Renew the API key?") }
    public static var renewKeyMessage: String {
        t("Les applications qui utilisent l'ancienne clé cesseront de fonctionner.",
          "Apps using the old key will stop working.")
    }
    public static var renew: String { t("Renouveler", "Renew") }
    public static var clearKeyTitle: String { t("Effacer la clé d'API ?", "Clear the API key?") }
    public static var clearKeyMessage: String {
        t("Les applications qui utilisent cette clé cesseront de fonctionner.", "Apps using this key will stop working.")
    }
    public static var clear: String { t("Effacer", "Clear") }
    public static var none: String { t("Aucune", "None") }
    public static var paste: String { t("Coller…", "Paste…") }
    public static var save: String { t("Enregistrer", "Save") }
    public static var generate: String { t("Générer", "Generate") }
    public static var keyEmpty: String { t("La clé d'API ne peut pas être vide", "The API key cannot be empty") }
    public static var licensesAndSources: String { t("Licences et sources", "Licenses and sources") }
    public static var licenses: String { t("Licences", "Licenses") }
    public static var openLicenses: String {
        t("Ouvrir les licences des composants tiers", "Open the licenses of third-party components")
    }
    public static var sourceCode: String { t("Code source", "Source code") }
    public static var openRepository: String { t("Ouvrir le dépôt d'Odyssai-one", "Open the Odyssai-one repository") }
    public static var agplLicense: String { t("Licence AGPL v3", "AGPL v3 license") }
}
