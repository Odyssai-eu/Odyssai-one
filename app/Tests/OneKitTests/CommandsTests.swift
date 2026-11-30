import Testing
import OneKit

private func state(server: String, runner: String) -> ServerState {
    ServerState(server: server, runner: runner)
}

@Suite("Commands : règles pures")
struct CommandsTests {
    @Test("commandes disponibles selon server x runner", arguments: [
        ("running", "absent", Set<Command>([.stop])),
        ("running", "loading", Set<Command>([.stop])),
        ("running", "ready", Set<Command>([.stop, .unload])),
        ("running", "busy", Set<Command>([.stop, .cancel, .unload])),
        ("running", "stopping", Set<Command>([.stop])),
        ("running", "error", Set<Command>([.stop, .unload])),
        ("stopped", "absent", Set<Command>([.start])),
        ("stopped", "loading", Set<Command>([.start])),
        ("stopped", "ready", Set<Command>([.start, .unload])),
        ("stopped", "busy", Set<Command>([.start, .cancel, .unload])),
        ("stopped", "stopping", Set<Command>([.start])),
        ("stopped", "error", Set<Command>([.start, .unload])),
    ])
    func availableCommands(server: String, runner: String, expected: Set<Command>) {
        #expect(Commands.available(for: state(server: server, runner: runner)) == expected)
    }

    @Test("serveur injoignable : aucune commande")
    func unreachableHasNoCommand() {
        #expect(Commands.available(for: nil).isEmpty)
    }

    @Test("changement de rôle seulement sans modèle chargé")
    func canChangeRole() {
        #expect(Commands.canChangeRole(for: nil) == false)
        #expect(Commands.canChangeRole(for: state(server: "running", runner: "absent")))
        for runner in ["loading", "ready", "busy", "stopping", "error"] {
            #expect(Commands.canChangeRole(for: state(server: "running", runner: runner)) == false)
        }
    }

    @Test("lot continu seulement sans modèle chargé, comme le rôle")
    func canChangeBatch() {
        #expect(Commands.canChangeBatch(for: nil) == false)
        #expect(Commands.canChangeBatch(for: state(server: "running", runner: "absent")))
        for runner in ["loading", "ready", "busy", "stopping", "error"] {
            #expect(Commands.canChangeBatch(for: state(server: "running", runner: runner)) == false)
        }
    }

    @Test("changement de mode seulement sans modèle chargé")
    func canChangeMode() {
        #expect(Commands.canChangeMode(for: nil) == false)
        #expect(Commands.canChangeMode(for: state(server: "running", runner: "absent")))
        #expect(Commands.canChangeMode(for: state(server: "stopped", runner: "absent")))
        for runner in ["loading", "ready", "busy", "stopping", "error"] {
            #expect(Commands.canChangeMode(for: state(server: "running", runner: runner)) == false)
        }
    }

    @Test("chemin de la route POST")
    func paths() {
        #expect(Commands.path(for: .start) == "/admin/start")
        #expect(Commands.path(for: .stop) == "/admin/stop")
        #expect(Commands.path(for: .cancel) == "/admin/cancel")
        #expect(Commands.path(for: .unload) == "/admin/unload")
    }

    @Test("libellés français")
    func labels() {
        #expect(Commands.label(for: .start) == "Reprendre")
        #expect(Commands.label(for: .stop) == "Suspendre")
        #expect(Commands.label(for: .cancel) == "Annuler")
        #expect(Commands.label(for: .unload) == "Décharger")
    }

    @Test("symboles SF")
    func symbols() {
        #expect(Commands.symbol(for: .start) == "play.fill")
        #expect(Commands.symbol(for: .stop) == "pause.fill")
        #expect(Commands.symbol(for: .cancel) == "xmark.circle")
        #expect(Commands.symbol(for: .unload) == "eject.fill")
    }
}
