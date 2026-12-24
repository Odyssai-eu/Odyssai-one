import Foundation

/// Decides whether the server that just died should be restarted. Pure type: no clock, no side effects.
public struct RestartPolicy: Sendable, Equatable {
    /// Maximum number of deaths tolerated within the window, including the current death.
    public var maxRestarts: Int
    /// Width of the window, in seconds, ending at the most recent death.
    public var window: TimeInterval
    /// Delay before restarting, in seconds.
    public var delay: TimeInterval

    public enum Decision: Sendable, Equatable {
        case restart(after: TimeInterval)
        case giveUp
    }

    public init(maxRestarts: Int = 5, window: TimeInterval = 60, delay: TimeInterval = 2) {
        self.maxRestarts = maxRestarts
        self.window = window
        self.delay = delay
    }

    /// `deaths`: dates of the server deaths, including the most recent one. Returns the decision for that last death.
    public func decide(deaths: [Date]) -> Decision {
        guard let latest = deaths.max() else {
            return .restart(after: delay)
        }
        // Bounds inclusive: a death exactly `window` seconds before the latest one counts.
        let inWindow = deaths.filter { latest.timeIntervalSince($0) <= window }
        return inWindow.count > maxRestarts ? .giveUp : .restart(after: delay)
    }
}
