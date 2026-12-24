import Foundation
import Testing
import OneKit

@Suite("RestartPolicy.decide")
struct RestartPolicyTests {
    private let origin = Date(timeIntervalSinceReferenceDate: 1_000_000)

    private func at(_ seconds: Double) -> Date {
        origin.addingTimeInterval(seconds)
    }

    @Test("no death: restart")
    func noDeath() {
        #expect(RestartPolicy().decide(deaths: []) == .restart(after: 2))
    }

    @Test("1 to 5 deaths in 60 s: restart")
    func fewDeaths() {
        for count in 1...5 {
            let deaths = (0..<count).map { at(Double($0) * 5) }
            #expect(RestartPolicy().decide(deaths: deaths) == .restart(after: 2))
        }
    }

    @Test("6th death within the window: give up")
    func sixthDeathInWindow() {
        let deaths = (0..<6).map { at(Double($0) * 5) }
        #expect(RestartPolicy().decide(deaths: deaths) == .giveUp)
    }

    @Test("6 deaths, the first more than 60 s before the last: restart")
    func oldDeathOutsideWindow() {
        let deaths = [at(0), at(10), at(20), at(30), at(40), at(61)]
        #expect(RestartPolicy().decide(deaths: deaths) == .restart(after: 2))
    }

    @Test("unsorted list: same decision")
    func unsortedDeaths() {
        let deaths = [at(25), at(0), at(20), at(5), at(10), at(15)]
        #expect(RestartPolicy().decide(deaths: deaths) == .giveUp)
    }

    @Test("a death at exactly 60 s counts")
    func windowBoundaryInclusive() {
        let deaths = [at(0), at(60)]
        #expect(RestartPolicy(maxRestarts: 1).decide(deaths: deaths) == .giveUp)
    }

    @Test("a death at 60.5 s is no longer in the window")
    func windowBoundaryExclusive() {
        let deaths = [at(0), at(60.5)]
        #expect(RestartPolicy(maxRestarts: 1).decide(deaths: deaths) == .restart(after: 2))
    }

    @Test("custom parameters")
    func customParameters() {
        let policy = RestartPolicy(maxRestarts: 1, window: 60, delay: 0.05)
        #expect(policy.decide(deaths: [at(0)]) == .restart(after: 0.05))
        #expect(policy.decide(deaths: [at(0), at(1)]) == .giveUp)
    }
}
