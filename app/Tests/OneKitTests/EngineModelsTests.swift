import Foundation
import Testing
import OneKit

/// Real response from GET /admin/state, copied verbatim.
private let realStateJSON = #"""
{"version": "0.1.0", "mode": "normal", "server": "running", "runner": "absent", "kind": null, "model": null, "queue": 0, "tps": null, "error": null, "restart_required": false, "endpoint": null, "cluster": "", "role": "replica", "targets": []}
"""#

/// Real response from GET /admin/activity, copied verbatim.
private let realActivityJSON = #"""
{"events": [{"seq": 1, "ts": 1795820020.758673, "kind": "load", "detail": {"model": "m"}}, {"seq": 2, "ts": 1795820020.7586749, "kind": "done", "detail": {"id": "chatcmpl-1", "finish_reason": "stop", "tokens": 42, "tps": 31.5}}, {"seq": 3, "ts": 1795820020.7586749, "kind": "error", "detail": {"message": "boom"}}]}
"""#

/// The `{"events": [...]}` envelope as returned by the server, decoded without the client's tolerant logic.
private struct Page: Decodable {
    let events: [ActivityEvent]
}

private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(json.utf8))
}

private func event(_ kind: String, _ detail: [String: DetailValue] = [:]) -> ActivityEvent {
    ActivityEvent(seq: 1, ts: 1_795_820_020.758673, kind: kind, detail: detail)
}

@Suite("ServerState decoding")
struct ServerStateDecodingTests {
    @Test("real response from /admin/state")
    func realState() throws {
        let state = try decode(ServerState.self, realStateJSON)
        #expect(state == ServerState(
            version: "0.1.0",
            mode: "normal",
            server: "running",
            runner: "absent",
            kind: nil,
            model: nil,
            queue: 0,
            tps: nil,
            error: nil,
            restartRequired: false,
            endpoint: nil,
            cluster: "",
            role: "replica",
            targets: []
        ))
    }

    @Test("extra fields ignored, missing fields replaced by default values")
    func extraAndMissingFields() throws {
        let json = #"""
        {"server": "stopped", "runner": "ready", "model": "qwen", "tps": 12, "futur": {"x": [1, 2]}, "nouveau": true}
        """#
        let state = try decode(ServerState.self, json)
        #expect(state.server == "stopped")
        #expect(state.runner == "ready")
        #expect(state.model == "qwen")
        #expect(state.tps == 12)
        #expect(state.mode == "normal")
        #expect(state.queue == 0)
        #expect(state.restartRequired == false)
        #expect(state.targets.isEmpty)
        #expect(state.version == "")
    }

    @Test("unknown runner and mode values kept without failing")
    func unknownValues() throws {
        let json = #"{"mode": "turbo", "runner": "warming", "kind": "embedding"}"#
        let state = try decode(ServerState.self, json)
        #expect(state.mode == "turbo")
        #expect(state.runner == "warming")
        #expect(state.kind == "embedding")
    }

    @Test("targets with served and queue")
    func targets() throws {
        let json = #"{"targets": [{"name": "a", "queue": 2, "served": 3}, {"name": "b"}]}"#
        let state = try decode(ServerState.self, json)
        #expect(state.targets == [
            ServerState.Target(name: "a", queue: 2, served: 3),
            ServerState.Target(name: "b", queue: 0, served: 0),
        ])
    }

    @Test("restart_required read under its snake_case name")
    func restartRequired() throws {
        let state = try decode(ServerState.self, #"{"restart_required": true}"#)
        #expect(state.restartRequired)
    }
}

@Suite("ActivityEvent decoding")
struct ActivityEventDecodingTests {
    @Test("real response from /admin/activity")
    func realActivity() throws {
        let events = try decode(Page.self, realActivityJSON).events
        #expect(events.count == 3)
        #expect(events[0] == ActivityEvent(seq: 1, ts: 1795820020.758673, kind: "load", detail: ["model": .string("m")]))
        #expect(events[1].id == 2)
        #expect(events[1].detail == [
            "id": .string("chatcmpl-1"),
            "finish_reason": .string("stop"),
            "tokens": .number(42),
            "tps": .number(31.5),
        ])
        #expect(events[2].detail == ["message": .string("boom")])
    }

    @Test("detail: number, boolean, null, nested object and array")
    func detailValues() throws {
        let json = #"""
        {"events": [{"seq": 9, "ts": 1.5, "kind": "x", "detail": {"n": 3.5, "b": true, "s": "a", "z": null, "o": {"k": 1}, "a": [1, 2]}}]}
        """#
        let detail = try decode(Page.self, json).events[0].detail
        #expect(detail["n"] == .number(3.5))
        #expect(detail["b"] == .bool(true))
        #expect(detail["s"] == .string("a"))
        #expect(detail["z"] == .null)
        #expect(detail["o"] == .null)
        #expect(detail["a"] == .null)
    }

    @Test("extra fields ignored in an event")
    func extraEventFields() throws {
        let json = #"{"events": [{"seq": 4, "ts": 2, "kind": "stop", "detail": {}, "source": "futur"}]}"#
        let events = try decode(Page.self, json).events
        #expect(events == [ActivityEvent(seq: 4, ts: 2, kind: "stop")])
    }
}

@Suite("ActivityFormat.label")
struct ActivityFormatLabelTests {
    @Test("load with and without model")
    func load() {
        #expect(ActivityFormat.label(for: event("load", ["model": .string("m")])) == "Chargement de m")
        #expect(ActivityFormat.label(for: event("load")) == "Chargement du modèle")
    }

    @Test("loaded with and without model")
    func loaded() {
        #expect(ActivityFormat.label(for: event("loaded", ["model": .string("m")])) == "m prêt")
        #expect(ActivityFormat.label(for: event("loaded")) == "Modèle prêt")
    }

    @Test("unload with and without model")
    func unload() {
        #expect(ActivityFormat.label(for: event("unload", ["model": .string("m")])) == "Déchargement de m")
        #expect(ActivityFormat.label(for: event("unload")) == "Déchargement")
    }

    @Test("request")
    func request() {
        #expect(ActivityFormat.label(for: event("request")) == "Requête")
    }

    @Test("done complete: tokens and throughput to one decimal, French comma")
    func doneComplete() {
        let label = ActivityFormat.label(for: event("done", [
            "finish_reason": .string("stop"),
            "tokens": .number(42),
            "tps": .number(31.5),
        ]))
        #expect(label == "Réponse : 42 tokens, 31,5 tok/s")
    }

    @Test("done without tps")
    func doneWithoutTps() {
        let label = ActivityFormat.label(for: event("done", ["tokens": .number(42)]))
        #expect(label == "Réponse : 42 tokens")
    }

    @Test("done without tokens or tps")
    func doneEmpty() {
        #expect(ActivityFormat.label(for: event("done")) == "Réponse")
    }

    @Test("done cancelled")
    func doneCancelled() {
        let label = ActivityFormat.label(for: event("done", [
            "finish_reason": .string("cancelled"),
            "tokens": .number(3),
        ]))
        #expect(label == "Requête annulée")
    }

    @Test("cancel")
    func cancel() {
        #expect(ActivityFormat.label(for: event("cancel")) == "Annulation")
    }

    @Test("error with and without message")
    func error() {
        #expect(ActivityFormat.label(for: event("error", ["message": .string("boom")])) == "Erreur : boom")
        #expect(ActivityFormat.label(for: event("error")) == "Erreur")
    }

    @Test("start and stop")
    func startStop() {
        #expect(ActivityFormat.label(for: event("start")) == "Service repris")
        #expect(ActivityFormat.label(for: event("stop")) == "Service suspendu")
    }

    @Test("unknown kind rendered as-is")
    func unknownKind() {
        #expect(ActivityFormat.label(for: event("frobnicate")) == "frobnicate")
    }
}

@Suite("ActivityFormat.time")
struct ActivityFormatTimeTests {
    @Test("HH:mm:ss in a fixed time zone")
    func fixedZones() {
        let ts = 1795820020.758673
        #expect(ActivityFormat.time(ts, timeZone: TimeZone(identifier: "UTC")!) == "22:53:40")
        #expect(ActivityFormat.time(ts, timeZone: TimeZone(secondsFromGMT: 3600)!) == "23:53:40")
    }
}
