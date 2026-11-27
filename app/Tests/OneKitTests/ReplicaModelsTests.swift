import Foundation
import Testing
@testable import OneKit

private func decode<T: Decodable>(_ type: T.Type, _ json: String) throws -> T {
    try JSONDecoder().decode(T.self, from: Data(json.utf8))
}

@Suite("Modèles de grappe : décodage des réponses réelles")
struct ReplicaModelsTests {
    @Test("GET /admin/peers : un pair, txt en chaînes")
    func peers() throws {
        let page = try decode(PeersPage.self, """
        {"peers":[{"name":"mini-salon","host":"mini-salon.local","port":8686,
        "txt":{"role":"master","version":"0.1.0","model":"","cluster":"1a2b3c4d"}}]}
        """)
        #expect(page.peers == [Peer(name: "mini-salon", host: "mini-salon.local", port: 8686,
                                    txt: ["role": "master", "version": "0.1.0", "model": "", "cluster": "1a2b3c4d"])])
        #expect(page.peers[0].role == "master")
    }

    @Test("pair : clés inconnues ignorées, valeur non textuelle de txt écartée sans perdre les autres")
    func peerTolerant() throws {
        let peer = try decode(Peer.self, """
        {"name":"mac-bureau","host":"mac-bureau.local","port":8686,"extra":{"x":1},
        "txt":{"role":"replica","version":3}}
        """)
        #expect(peer.name == "mac-bureau")
        #expect(peer.role == "replica")
        #expect(peer.txt == ["role": "replica"])
    }

    @Test("GET /admin/replicas : prêt, en synchro, en erreur, injoignable, avec null et clés en plus")
    func replicas() throws {
        let page = try decode(ReplicasPage.self, """
        {"replicas":[
          {"name":"mini-salon","host":"mini-salon.local","port":8686,"status":"ok","runner":"ready",
           "model":"mlx-community/Qwen3-4B-4bit","queue":0,"tps":31.5,"free_disk_bytes":120000000000,
           "ram_bytes":34359738368,"phase":"ready","bytes_done":null,"bytes_total":null,"error":null,"inconnu":true},
          {"name":"mini-studio","host":"mini-studio.local","port":8686,"status":"ok","runner":null,"model":null,
           "queue":null,"tps":null,"free_disk_bytes":null,"ram_bytes":null,"phase":"syncing",
           "bytes_done":1200000000,"bytes_total":2400000000,"error":null},
          {"name":"mac-studio-2","host":"mac-studio-2.local","port":8686,"status":"ok","phase":"error",
           "error":"model_too_large"},
          {"name":"mac-atelier","host":"mac-atelier.local","port":8686,"status":"unreachable","phase":"idle",
           "runner":null,"model":null,"queue":null,"tps":null,"error":null}
        ]}
        """)
        #expect(page.replicas.map(\.name) == ["mini-salon", "mini-studio", "mac-studio-2", "mac-atelier"])
        let ready = page.replicas[0]
        #expect(ready.phase == "ready")
        #expect(ready.queue == 0)
        #expect(ready.tps == 31.5)
        #expect(ready.freeDiskBytes == 120_000_000_000)
        #expect(ready.ramBytes == 34_359_738_368)
        #expect(ready.bytesDone == nil)
        let syncing = page.replicas[1]
        #expect(syncing.runner == nil)
        #expect(syncing.bytesDone == 1_200_000_000)
        #expect(syncing.bytesTotal == 2_400_000_000)
        #expect(page.replicas[2].error == "model_too_large")
        #expect(page.replicas[3].status == "unreachable")
    }

    @Test("un replica mal formé est écarté, les autres sont gardés")
    func malformedReplicaSkipped() throws {
        let page = try decode(ReplicasPage.self, """
        {"replicas":[{"name":"ok-1","phase":"ready"},{"name":42,"phase":"ready"},{"name":"ok-2"}]}
        """)
        #expect(page.replicas.map(\.name) == ["ok-1", "ok-2"])
    }

    @Test("POST /admin/cluster/pairing-code : code et expires_at")
    func pairingCode() throws {
        let code = try decode(PairingCode.self, #"{"code":"12345678","expires_at":1795820600.0}"#)
        #expect(code == PairingCode(code: "12345678", expiresAt: 1795820600.0))
    }

    @Test("GET /admin/config : sous-ensemble utile, le reste ignoré")
    func config() throws {
        let config = try decode(EngineConfig.self, """
        {"mode":"replica","host":"0.0.0.0","port":8686,"autoload":false,"model":null,
         "api_key_set":true,"published":true,"workers":4}
        """)
        #expect(config == EngineConfig(mode: "replica", host: "0.0.0.0", port: 8686, autoload: false,
                                       apiKeySet: true, published: true))
    }

    @Test("config vide : valeurs par défaut sûres (non publié, sans clé)")
    func configDefaults() throws {
        let config = try decode(EngineConfig.self, "{}")
        #expect(config == EngineConfig(mode: "normal", host: "127.0.0.1", port: 8686, autoload: false,
                                       apiKeySet: false, published: false))
    }

    @Test("POST /admin/cluster/join : joined et cluster")
    func joinResult() throws {
        let result = try decode(JoinResult.self, #"{"joined":true,"cluster":"1a2b3c4d"}"#)
        #expect(result.joined)
        #expect(result.cluster == "1a2b3c4d")
    }

    @Test("ReplicaStatus : statut et erreur de l'état par défaut quand les champs manquent")
    func replicaDefaults() throws {
        let replica = try decode(ReplicaStatus.self, #"{"name":"x"}"#)
        #expect(replica.status == "ok")
        #expect(replica.phase == "idle")
        #expect(replica.error == nil)
    }
}
