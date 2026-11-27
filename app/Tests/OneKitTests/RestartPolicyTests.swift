import Foundation
import Testing
import OneKit

@Suite("RestartPolicy.decide")
struct RestartPolicyTests {
    private let origin = Date(timeIntervalSinceReferenceDate: 1_000_000)

    private func at(_ seconds: Double) -> Date {
        origin.addingTimeInterval(seconds)
    }

    @Test("aucune mort : relance")
    func noDeath() {
        #expect(RestartPolicy().decide(deaths: []) == .restart(after: 2))
    }

    @Test("1 à 5 morts en 60 s : relance")
    func fewDeaths() {
        for count in 1...5 {
            let deaths = (0..<count).map { at(Double($0) * 5) }
            #expect(RestartPolicy().decide(deaths: deaths) == .restart(after: 2))
        }
    }

    @Test("6e mort dans la fenêtre : abandon")
    func sixthDeathInWindow() {
        let deaths = (0..<6).map { at(Double($0) * 5) }
        #expect(RestartPolicy().decide(deaths: deaths) == .giveUp)
    }

    @Test("6 morts dont la première est à plus de 60 s de la dernière : relance")
    func oldDeathOutsideWindow() {
        let deaths = [at(0), at(10), at(20), at(30), at(40), at(61)]
        #expect(RestartPolicy().decide(deaths: deaths) == .restart(after: 2))
    }

    @Test("liste non triée : même décision")
    func unsortedDeaths() {
        let deaths = [at(25), at(0), at(20), at(5), at(10), at(15)]
        #expect(RestartPolicy().decide(deaths: deaths) == .giveUp)
    }

    @Test("une mort à exactement 60 s compte")
    func windowBoundaryInclusive() {
        let deaths = [at(0), at(60)]
        #expect(RestartPolicy(maxRestarts: 1).decide(deaths: deaths) == .giveUp)
    }

    @Test("une mort à 60,5 s n'est plus dans la fenêtre")
    func windowBoundaryExclusive() {
        let deaths = [at(0), at(60.5)]
        #expect(RestartPolicy(maxRestarts: 1).decide(deaths: deaths) == .restart(after: 2))
    }

    @Test("paramètres personnalisés")
    func customParameters() {
        let policy = RestartPolicy(maxRestarts: 1, window: 60, delay: 0.05)
        #expect(policy.decide(deaths: [at(0)]) == .restart(after: 0.05))
        #expect(policy.decide(deaths: [at(0), at(1)]) == .giveUp)
    }
}
