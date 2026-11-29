import Testing
import OneKit

@Suite("DashboardSection : onglets du tableau de bord")
struct DashboardSectionTests {
    @Test("ordre des onglets dans la barre laterale")
    func order() {
        #expect(DashboardSection.allCases == [.overview, .models, .cluster, .settings])
    }

    @Test("titres et symboles de chaque onglet", arguments: [
        (DashboardSection.overview, "Vue d'ensemble", "gauge.with.dots.needle.67percent"),
        (DashboardSection.models, "Modèles", "square.stack.3d.up"),
        (DashboardSection.cluster, "Grappe", "point.3.connected.trianglepath.dotted"),
        (DashboardSection.settings, "Réglages", "gearshape"),
    ])
    func titleAndSymbol(section: DashboardSection, title: String, symbol: String) {
        #expect(section.title == title)
        #expect(section.symbol == symbol)
    }

    @Test("identifiant stable : la valeur brute")
    func identifier() {
        #expect(DashboardSection.cluster.id == "cluster")
    }
}
