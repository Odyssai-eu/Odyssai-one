import Foundation

/// Commands that the menu can send to the server.
public enum Command: String, Sendable, CaseIterable {
    case start, stop, cancel, unload
}

/// Pure rules: which commands make sense in a given state. No network access.
public enum Commands {
    /// The commands that make sense in this state. `state == nil` (unreachable) -> none.
    public static func available(for state: ServerState?) -> Set<Command> {
        guard let state else {
            return []
        }
        var result: Set<Command> = []
        if state.server == "stopped" {
            result.insert(.start)
        }
        if state.server == "running" {
            result.insert(.stop)
        }
        if state.runner == "busy" {
            result.insert(.cancel)
        }
        // A runner in error must be able to be unloaded.
        if ["ready", "busy", "error"].contains(state.runner) {
            result.insert(.unload)
        }
        return result
    }

    /// The mode only changes if no model is loaded or loading.
    public static func canChangeMode(for state: ServerState?) -> Bool {
        guard let state else {
            return false
        }
        return state.runner == "absent"
    }

    /// The role only changes if no chat model is loaded or loading: leaving the
    /// master role detaches the replicas, and returning to it does not push the model back to them.
    public static func canChangeRole(for state: ServerState?) -> Bool {
        canChangeMode(for: state)
    }

    /// Continuous batching only changes with no model loaded or loading, as on the server side.
    public static func canChangeBatch(for state: ServerState?) -> Bool {
        canChangeMode(for: state)
    }

    public static func path(for command: Command) -> String {
        "/admin/\(command.rawValue)"
    }

    public static func label(for command: Command) -> String {
        switch command {
        case .start: Copy.commandStart
        case .stop: Copy.commandStop
        case .cancel: Copy.cancel
        case .unload: Copy.commandUnload
        }
    }

    /// SF Symbol name of the command.
    public static func symbol(for command: Command) -> String {
        switch command {
        case .start: "play.fill"
        case .stop: "pause.fill"
        case .cancel: "xmark.circle"
        case .unload: "eject.fill"
        }
    }
}
