"""Synchronisation cote master : manifeste, choix du fichier servi, plages, routes signees.

Les unitaires travaillent sur des modeles factices dans `tmp_path`. Le bout en bout relie un vrai serveur
sur 127.0.0.1 (fixture `node` de conftest) et signe les requetes avec `cluster_auth.signed_request`.
Aucun test ne contacte Internet. Chaque requete HTTP a un delai de 5 s.
"""

import hashlib
import json
import os
import socket
import struct
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from one import models, sync_master
from one.cluster_auth import signed_request

SECRET = "a1" * 32
OTHER = "c3" * 32
TIMEOUT = 5
MANIFEST = sync_master.MANIFEST_NAME
CONFIG = b'{"model_type": "demo"}'
WEIGHTS = bytes(range(256)) * 4  # 1024 octets
SUB = b"sub-file-content"  # 16 octets
BIG = (bytes(range(256)) * 12289)[: 3 * 1024 * 1024 + 5]  # plusieurs blocs de 1 Mio
HUGE = bytes(range(256)) * (32 * 4096)  # 32 Mio : assez pour bloquer l'envoi si le client part
SECRET_TEXT = b"TOP-SECRET-CONTENT"
LEAK_TEXT = b"LEAK-CONTENT"


# --- helpers ----------------------------------------------------------------------------------------


def write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def make_model(models_dir: Path, name: str = "demo", weights: bytes = WEIGHTS) -> Path:
    model = models_dir / name
    write(model / "config.json", CONFIG)
    write(model / "model.safetensors", weights)
    write(model / "sub" / "file.bin", SUB)
    return model


def lower(headers) -> dict[str, str]:
    return {key.lower(): value for key, value in headers.items()}


def send(req: urllib.request.Request) -> tuple[int, dict[str, str], bytes]:
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return resp.status, lower(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, lower(err.headers), err.read()


def get(base: str, path: str, secret: str = SECRET, range_header: str | None = None):
    req = signed_request(secret, "GET", base + path)
    if range_header is not None:
        req.add_header("Range", range_header)
    return send(req)


def error_type(body: bytes) -> str:
    return json.loads(body)["error"]["type"]


@pytest.fixture
def hashes(monkeypatch):
    """Liste des chemins passes a `models.sha256_file` : un élément par hachage réel."""
    seen: list[Path] = []
    real = models.sha256_file

    def counting(path):
        seen.append(Path(path))
        return real(path)

    monkeypatch.setattr(models, "sha256_file", counting)
    return seen


@pytest.fixture
def master(node):
    """Serveur master avec deux modeles (`demo`, `big`), un lien HF, un lien de dossier sortant, un secret."""
    engine, base = node("master", role="master", cluster_secret=SECRET)
    models_dir = engine.config.models_dir
    demo = make_model(models_dir, "demo")
    make_model(models_dir, "big", weights=BIG)
    write(demo / ".DS_Store", b"finder")
    write(demo / ".odyssai-one-origin.json", b"{}")
    # Forme du cache Hugging Face : le poids est un lien vers un blob hors du modele.
    write(models_dir.parent / "blobs" / "abc", b"HF-BLOB")
    os.symlink(models_dir.parent / "blobs" / "abc", demo / "hf.bin")
    # Lien de dossier sortant : son contenu ne doit jamais sortir.
    outside = models_dir.parent / "outside"
    write(outside / "leak.txt", LEAK_TEXT)
    os.symlink(outside, demo / "linkdir")
    # Fichier secret, hors du modele et hors du dossier des modeles.
    write(models_dir.parent / "secret.txt", SECRET_TEXT)
    return base, models_dir


# --- unitaires : model_files ------------------------------------------------------------------------


def test_model_files_is_sorted_and_skips_internal_and_hidden_entries(tmp_path):
    model = make_model(tmp_path / "models")
    write(model / MANIFEST, b"{}")
    write(model / ".odyssai-one-origin.json", b"{}")
    write(model / "x.partial" / "part.bin", b"p")
    write(model / ".DS_Store", b"d")
    write(model / ".git" / "HEAD", b"ref")
    write(model / ".cache" / "entry", b"c")
    assert sync_master.model_files(model) == ["config.json", "model.safetensors", "sub/file.bin"]


def test_file_symlink_to_a_blob_outside_the_model_is_listed(tmp_path):
    # Forme du cache Hugging Face : snap/rev/model.safetensors -> ../../blobs/abc (tmp/blobs/abc).
    write(tmp_path / "blobs" / "abc", b"BLOB")
    snap = tmp_path / "snap" / "rev"
    write(snap / "config.json", CONFIG)
    os.symlink("../../blobs/abc", snap / "model.safetensors")
    assert sync_master.model_files(snap) == ["config.json", "model.safetensors"]
    assert sync_master.safe_file(snap, "model.safetensors").read_bytes() == b"BLOB"


def test_directory_symlink_leaving_the_model_is_not_followed(tmp_path):
    outside = tmp_path / "outside"
    write(outside / "leak.txt", LEAK_TEXT)
    model = make_model(tmp_path / "models")
    os.symlink(outside, model / "linkdir")
    assert not any(rel.startswith("linkdir") for rel in sync_master.model_files(model))
    assert sync_master.safe_file(model, "linkdir/leak.txt") is None


def test_broken_symlink_is_ignored(tmp_path):
    model = make_model(tmp_path / "models")
    os.symlink(tmp_path / "nowhere", model / "broken.bin")
    assert "broken.bin" not in sync_master.model_files(model)


def test_directory_loop_inside_the_model_terminates(tmp_path):
    model = make_model(tmp_path / "models")
    os.symlink(model, model / "sub" / "loop")
    assert sync_master.model_files(model) == ["config.json", "model.safetensors", "sub/file.bin"]


# --- unitaires : manifest ---------------------------------------------------------------------------


def test_manifest_gives_sizes_hashes_and_total(tmp_path):
    model = make_model(tmp_path / "models")
    doc = sync_master.manifest("demo", model)
    assert doc["id"] == "demo"
    assert [item["path"] for item in doc["files"]] == ["config.json", "model.safetensors", "sub/file.bin"]
    for item in doc["files"]:
        data = (model / item["path"]).read_bytes()
        assert item["size"] == len(data)
        assert item["sha256"] == hashlib.sha256(data).hexdigest()
    assert doc["total_bytes"] == len(CONFIG) + len(WEIGHTS) + len(SUB)


def test_manifest_writes_the_cache_file(tmp_path):
    model = make_model(tmp_path / "models")
    sync_master.manifest("demo", model)
    cache = json.loads((model / MANIFEST).read_text(encoding="utf-8"))
    assert set(cache["files"]) == {"config.json", "model.safetensors", "sub/file.bin"}


def test_second_manifest_rereads_no_file(tmp_path, hashes):
    model = make_model(tmp_path / "models")
    sync_master.manifest("demo", model)
    assert len(hashes) == 3
    hashes.clear()
    sync_master.manifest("demo", model)
    assert hashes == []


def test_only_a_changed_file_is_rehashed(tmp_path, hashes):
    model = make_model(tmp_path / "models")
    sync_master.manifest("demo", model)
    hashes.clear()
    weights = model / "model.safetensors"
    weights.write_bytes(b"changed" * 10)
    stat = weights.stat()
    os.utime(weights, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000_000))
    doc = sync_master.manifest("demo", model)
    assert hashes == [weights]
    entry = next(item for item in doc["files"] if item["path"] == "model.safetensors")
    assert entry["sha256"] == hashlib.sha256(b"changed" * 10).hexdigest()


def test_deleted_file_leaves_the_manifest_and_the_cache(tmp_path):
    model = make_model(tmp_path / "models")
    sync_master.manifest("demo", model)
    (model / "sub" / "file.bin").unlink()
    doc = sync_master.manifest("demo", model)
    assert [item["path"] for item in doc["files"]] == ["config.json", "model.safetensors"]
    cache = json.loads((model / MANIFEST).read_text(encoding="utf-8"))
    assert "sub/file.bin" not in cache["files"]


def test_corrupt_cache_is_ignored(tmp_path, hashes):
    model = make_model(tmp_path / "models")
    write(model / MANIFEST, b"{pas du json")
    doc = sync_master.manifest("demo", model)
    assert len(hashes) == 3
    assert doc["files"][0]["sha256"] == hashlib.sha256(CONFIG).hexdigest()
    assert set(json.loads((model / MANIFEST).read_text(encoding="utf-8"))["files"]) == {
        "config.json",
        "model.safetensors",
        "sub/file.bin",
    }


def test_read_only_model_dir_still_gives_a_manifest(tmp_path):
    model = make_model(tmp_path / "models")
    model.chmod(0o555)
    try:
        doc = sync_master.manifest("demo", model)
    finally:
        model.chmod(0o755)
    assert [item["path"] for item in doc["files"]] == ["config.json", "model.safetensors", "sub/file.bin"]
    assert not (model / MANIFEST).exists()


def test_simultaneous_manifests_hash_each_file_once(tmp_path, hashes):
    model = make_model(tmp_path / "models")
    results: list[dict] = []
    threads = [
        threading.Thread(target=lambda: results.append(sync_master.manifest("demo", model))) for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=TIMEOUT)
    assert len(results) == 2
    assert len(hashes) == 3


# --- unitaires : safe_file --------------------------------------------------------------------------


def test_safe_file_serves_a_listed_file(tmp_path):
    model = make_model(tmp_path / "models")
    assert sync_master.safe_file(model, "sub/file.bin") == model / "sub" / "file.bin"


@pytest.mark.parametrize(
    "rel",
    ["../x", "/etc/passwd", "a//b", "a\\b", "", "sub/../config.json", "missing.bin"],
)
def test_safe_file_refuses_anything_not_listed(tmp_path, rel):
    model = make_model(tmp_path / "models")
    assert sync_master.safe_file(model, rel) is None


def test_safe_file_refuses_an_excluded_file_that_exists(tmp_path):
    model = make_model(tmp_path / "models")
    write(model / MANIFEST, b"{}")
    assert sync_master.safe_file(model, MANIFEST) is None


# --- unitaires : parse_range ------------------------------------------------------------------------


def test_parse_range_forms():
    assert sync_master.parse_range(None, 1000) is None
    assert sync_master.parse_range("bytes=0-", 1000) == (0, 999)
    assert sync_master.parse_range("bytes=10-", 1000) == (10, 999)
    assert sync_master.parse_range("bytes=999-", 1000) == (999, 999)


@pytest.mark.parametrize("header", ["bytes=10-20", "bytes=-5", "items=0-", "bytes=abc-", "bytes=1000-"])
def test_parse_range_refuses_other_forms_and_out_of_size(header):
    assert sync_master.parse_range(header, 1000) == "invalid"


def test_parse_range_on_an_empty_file():
    assert sync_master.parse_range("bytes=0-", 0) is None
    assert sync_master.parse_range("bytes=1-", 0) == "invalid"


# --- HTTP : manifeste -------------------------------------------------------------------------------


def test_manifest_route_is_signed_and_matches_the_files(master):
    base, models_dir = master
    status, _, body = get(base, "/cluster/model/manifest?id=demo")
    assert status == 200
    doc = json.loads(body)
    assert doc["id"] == "demo"
    assert [item["path"] for item in doc["files"]] == [
        "config.json",
        "hf.bin",
        "model.safetensors",
        "sub/file.bin",
    ]
    for item in doc["files"]:
        data = (models_dir / "demo" / item["path"]).read_bytes()
        assert item["size"] == len(data)
        assert item["sha256"] == hashlib.sha256(data).hexdigest()
    assert doc["total_bytes"] == sum(item["size"] for item in doc["files"])


def test_manifest_route_refuses_unsigned_and_wrong_secret(master):
    base, _ = master
    assert send(urllib.request.Request(base + "/cluster/model/manifest?id=demo"))[0] == 401
    assert get(base, "/cluster/model/manifest?id=demo", secret=OTHER)[0] == 401


def test_manifest_route_unknown_or_missing_id(master):
    base, _ = master
    status, _, body = get(base, "/cluster/model/manifest?id=nope")
    assert status == 404 and error_type(body) == "unknown_model"
    status, _, body = get(base, "/cluster/model/manifest")
    assert status == 400 and error_type(body) == "invalid_request_error"


# --- HTTP : fichiers --------------------------------------------------------------------------------


def test_whole_file_is_served_byte_for_byte(master):
    base, models_dir = master
    status, headers, body = get(base, "/cluster/model/file?id=demo&path=model.safetensors")
    assert status == 200
    assert body == WEIGHTS
    assert headers["content-length"] == str(len(WEIGHTS))
    assert headers["content-type"] == "application/octet-stream"
    assert headers["accept-ranges"] == "bytes"


def test_file_in_a_subfolder_and_a_file_link_are_served(master):
    base, _ = master
    status, _, body = get(base, "/cluster/model/file?id=demo&path=sub%2Ffile.bin")
    assert status == 200 and body == SUB
    status, _, body = get(base, "/cluster/model/file?id=demo&path=hf.bin")
    assert status == 200 and body == b"HF-BLOB"


def test_big_file_spanning_several_blocks_is_identical(master):
    base, _ = master
    status, headers, body = get(base, "/cluster/model/file?id=big&path=model.safetensors")
    assert status == 200
    assert headers["content-length"] == str(len(BIG))
    assert body == BIG


def test_range_returns_the_tail_with_content_range(master):
    base, _ = master
    size = len(BIG)
    status, headers, body = get(
        base, "/cluster/model/file?id=big&path=model.safetensors", range_header="bytes=1000-"
    )
    assert status == 206
    assert headers["content-range"] == f"bytes 1000-{size - 1}/{size}"
    assert headers["content-length"] == str(size - 1000)
    assert body == BIG[1000:]


def test_range_beyond_the_size_is_416(master):
    base, _ = master
    size = len(BIG)
    status, headers, _ = get(
        base, "/cluster/model/file?id=big&path=model.safetensors", range_header=f"bytes={size}-"
    )
    assert status == 416
    assert headers["content-range"] == f"bytes */{size}"


@pytest.mark.parametrize(
    "path",
    [
        "path=..%2F..%2Fsecret.txt",
        "path=%2Fetc%2Fpasswd",
        f"path={MANIFEST}",
        "path=linkdir%2Fleak.txt",
        "path=sub%2F..%2F..%2F..%2Fsecret.txt",
    ],
)
def test_traversal_and_excluded_paths_are_400_and_leak_nothing(master, path):
    base, _ = master
    get(base, "/cluster/model/manifest?id=demo")  # cree le fichier de cache, pour le cas exclu
    status, _, body = get(base, f"/cluster/model/file?id=demo&{path}")
    assert status == 400
    assert error_type(body) == "bad_path"
    assert SECRET_TEXT not in body and LEAK_TEXT not in body


def test_file_route_unknown_id_missing_path_and_auth(master):
    base, _ = master
    assert get(base, "/cluster/model/file?id=nope&path=config.json")[0] == 404
    assert get(base, "/cluster/model/file?id=demo")[0] == 400
    assert send(urllib.request.Request(base + "/cluster/model/file?id=demo&path=config.json"))[0] == 401
    assert get(base, "/cluster/model/file?id=demo&path=config.json", secret=OTHER)[0] == 401


def test_client_leaving_mid_download_leaves_the_server_usable(node):
    engine, base = node("master", role="master", cluster_secret=SECRET)
    make_model(engine.config.models_dir, "huge", weights=HUGE)
    port = int(base.rsplit(":", 1)[1])
    req = signed_request(SECRET, "GET", base + "/cluster/model/file?id=huge&path=model.safetensors")
    target = "/cluster/model/file?id=huge&path=model.safetensors"
    head = [f"GET {target} HTTP/1.1", f"Host: 127.0.0.1:{port}"]
    head += [f"{key}: {value}" for key, value in req.headers.items()] + ["Connection: close", "", ""]
    sock = socket.create_connection(("127.0.0.1", port), timeout=TIMEOUT)
    try:
        sock.sendall("\r\n".join(head).encode("ascii"))
        assert b"200 OK" in sock.recv(4096)
        # Fermeture brutale (RST) pendant l'envoi : le serveur doit encaisser sans trace.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    finally:
        sock.close()
    status, _, body = get(base, "/cluster/model/manifest?id=huge")
    assert status == 200
    assert json.loads(body)["id"] == "huge"
    status, _, body = get(base, "/cluster/model/file?id=huge&path=model.safetensors")
    assert status == 200 and body == HUGE
