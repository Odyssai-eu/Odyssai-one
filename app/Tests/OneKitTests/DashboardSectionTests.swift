import Testing
import OneKit

@Suite("DashboardSection: dashboard tabs")
struct DashboardSectionTests {
    @Test("order of tabs in the sidebar")
    func order() {
        #expect(DashboardSection.allCases == [.overview, .models, .cluster, .settings])
    }

    @Test("titles and symbols of each tab", arguments: [
        (DashboardSection.overview, "Vue d'ensemble", "gauge.with.dots.needle.67percent"),
        (DashboardSection.models, "Modèles", "square.stack.3d.up"),
        (DashboardSection.cluster, "Grappe", "point.3.connected.trianglepath.dotted"),
        (DashboardSection.settings, "Réglages", "gearshape"),
    ])
    func titleAndSymbol(section: DashboardSection, title: String, symbol: String) {
        #expect(section.title == title)
        #expect(section.symbol == symbol)
    }

    @Test("stable identifier: the raw value")
    func identifier() {
        #expect(DashboardSection.cluster.id == "cluster")
    }
}
