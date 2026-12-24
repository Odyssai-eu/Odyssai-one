/// Dashboard tabs, in sidebar order.
public enum DashboardSection: String, Sendable, CaseIterable, Identifiable {
    case overview
    case models
    case cluster
    case settings

    public var id: String {
        rawValue
    }

    /// Tab title: page header and sidebar.
    public var title: String {
        switch self {
        case .overview: Copy.sectionOverview
        case .models: Copy.sectionModels
        case .cluster: Copy.sectionCluster
        case .settings: Copy.sectionSettings
        }
    }

    /// SF Symbol name of the tab.
    public var symbol: String {
        switch self {
        case .overview: "gauge.with.dots.needle.67percent"
        case .models: "square.stack.3d.up"
        case .cluster: "point.3.connected.trianglepath.dotted"
        case .settings: "gearshape"
        }
    }
}
