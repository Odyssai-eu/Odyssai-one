"""Pairing and signing of calls between Macs in the cluster. Standard library only.

The local network is not encrypted: the cluster secret never travels in clear text. It is established by a
Diffie-Hellman exchange (RFC 3526, group 14) whose key is bound to the pairing code shown on the master.
Afterwards, each call between Macs (`/cluster/*`) is signed with this secret (HMAC-SHA256, timestamp window).
"""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable

CODE_TTL_S = 600
MAX_FAILURES = 5
SIGNATURE_WINDOW_S = 300

# RFC 3526 group 14: 2048-bit prime (Sophie Germain prime), generator 2.
_RFC3526_GROUP14 = (
    "FFFFFFFF FFFFFFFF C90FDAA2 2168C234 C4C6628B 80DC1CD1 "
    "29024E08 8A67CC74 020BBEA6 3B139B22 514A0879 8E3404DD "
    "EF9519B3 CD3A431B 302B0A6D F25F1437 4FE1356D 6D51C245 "
    "E485B576 625E7EC6 F44C42E9 A637ED6B 0BFF5CB6 F406B7ED "
    "EE386BFB 5A899FA5 AE9F2411 7C4B1FE6 49286651 ECE45B3D "
    "C2007CB8 A163BF05 98DA4836 1C55D39A 69163FA8 FD24CF5F "
    "83655D23 DCA3AD96 1C62F356 208552BB 9ED52907 7096966D "
    "670C354E 4ABC9804 F1746C08 CA18217C 32905E46 2E36CE3B "
    "E39E772C 180E8603 9B2783A2 EC07A28F B5C55DF0 6F4C52C9 "
    "DE2BCBF6 95581718 3995497C EA956AE5 15D22618 98FA0510 "
    "15728E5A 8AACAA68 FFFFFFFF FFFFFFFF"
)
P = int(_RFC3526_GROUP14.replace(" ", ""), 16)
G = 2
DH_PRIVATE_BITS = 256
SECRET_BYTES = 32

_PUBLIC_RE = re.compile(r"(?:0x)?[0-9a-fA-F]+")
_TIMESTAMP_RE = re.compile(r"[0-9]+")
_SECRET_RE = re.compile(r"[0-9a-fA-F]{64}")  # SECRET_BYTES * 2 hexadecimal characters


class JoinFailed(Exception):
    """Pairing failed (network, master refusal, invalid proof). Returned as 502."""


class Pairing:
    """Single-use pairing code, valid for `CODE_TTL_S` seconds. Thread-safe."""

    def __init__(self, now: Callable[[], float] = time.time):
        self._now = now
        self._lock = threading.Lock()
        self._code: str | None = None
        self._expires_at: float | None = None
        self._failures = 0

    def _expire_locked(self) -> None:
        if self._code is not None and self._expires_at is not None and self._now() >= self._expires_at:
            self._code = None
            self._expires_at = None

    def _invalidate_locked(self) -> None:
        self._code = None
        self._expires_at = None

    @property
    def active(self) -> bool:
        with self._lock:
            self._expire_locked()
            return self._code is not None

    @property
    def expires_at(self) -> float | None:
        with self._lock:
            self._expire_locked()
            return self._expires_at

    def new_code(self) -> str:
        """Draws an 8-digit code. Replaces the previous one and resets the failure counter to zero."""
        code = f"{secrets.randbelow(10**8):08d}"
        with self._lock:
            self._code = code
            self._expires_at = self._now() + CODE_TTL_S
            self._failures = 0
        return code

    def active_code(self) -> str | None:
        """The active code, or None if there is none (none, expired, consumed or invalidated)."""
        with self._lock:
            self._expire_locked()
            return self._code

    def check(self, code: str) -> bool:
        """True if `code` is the active code. A failure counts; on the `MAX_FAILURES`-th, the code is
        dropped."""
        with self._lock:
            self._expire_locked()
            if self._code is None:
                return False
            if hmac.compare_digest(code.encode("utf-8"), self._code.encode("utf-8")):
                return True
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._invalidate_locked()
            return False

    def record_failure(self) -> None:
        """Counts a proof failure against the active code. Invalidates the code on the `MAX_FAILURES`-th."""
        with self._lock:
            self._expire_locked()
            if self._code is None:
                return
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._invalidate_locked()

    def consume(self) -> None:
        """Single use: invalidates the code. Called when a pairing succeeds."""
        with self._lock:
            self._invalidate_locked()


# --- Diffie-Hellman --------------------------------------------------------------------------------


def dh_keypair() -> tuple[int, int]:
    """Returns (private, public). The private key is exactly 256 bits, drawn by `secrets`."""
    private = secrets.randbits(DH_PRIVATE_BITS) | (1 << (DH_PRIVATE_BITS - 1))
    return private, pow(G, private, P)


def parse_public(text: str) -> int:
    """Decodes a DH public key from hexadecimal (0x prefix accepted). Raises ValueError if invalid."""
    if not isinstance(text, str) or _PUBLIC_RE.fullmatch(text) is None:
        raise ValueError("DH public key: hexadecimal expected")
    value = int(text, 16)
    if not 2 <= value <= P - 2:
        raise ValueError("DH public key out of range [2, P-2]")
    return value


def dh_shared(private: int, peer_public: int) -> bytes:
    """Shared secret, as 256 big-endian bytes. Raises ValueError if `peer_public` is outside [2, P-2]."""
    if not isinstance(peer_public, int) or isinstance(peer_public, bool):
        raise ValueError("DH public key: integer expected")
    if not 2 <= peer_public <= P - 2:
        raise ValueError("DH public key out of range [2, P-2]")
    return pow(peer_public, private, P).to_bytes(256, "big")


def session_key(shared: bytes, code: str, client_public: int, server_public: int) -> bytes:
    """Session key: binds the DH secret, the pairing code and both public keys."""
    material = (
        b"odyssai-one-join\0"
        + shared
        + code.encode("utf-8")
        + hex(client_public).encode("ascii")
        + hex(server_public).encode("ascii")
    )
    return hashlib.sha256(material).digest()


def proof(key: bytes, role: str) -> str:
    """Proof of key possession, by role: "client" or "server"."""
    if role not in ("client", "server"):
        raise ValueError(f"unknown proof role: {role!r}")
    return hmac.new(key, b"proof:" + role.encode("ascii"), hashlib.sha256).hexdigest()


def _seal_mask(key: bytes) -> bytes:
    return hmac.new(key, b"seal", hashlib.sha256).digest()


def seal(key: bytes, secret_hex: str) -> str:
    """Encrypts the secret (32 bytes) by XOR with a key-derived mask. Returns hexadecimal."""
    if not _SECRET_RE.fullmatch(secret_hex):
        raise ValueError("cluster secret: 64 hexadecimal characters expected")
    raw = bytes.fromhex(secret_hex)
    return bytes(a ^ b for a, b in zip(raw, _seal_mask(key), strict=True)).hex()


def unseal(key: bytes, sealed: str) -> str:
    """Inverse of `seal`. A different key yields a different secret (no error): the proof is the
    protection."""
    if not isinstance(sealed, str) or not _SECRET_RE.fullmatch(sealed):
        raise ValueError("sealed secret: 64 hexadecimal characters expected")
    raw = bytes.fromhex(sealed)
    return bytes(a ^ b for a, b in zip(raw, _seal_mask(key), strict=True)).hex()


def new_secret() -> str:
    """Cluster secret: 32 random bytes, in hexadecimal."""
    return secrets.token_hex(SECRET_BYTES)


# --- call signing -----------------------------------------------------------------------------------


def sign(secret: str, method: str, path: str, body: bytes, timestamp: int) -> str:
    """HMAC-SHA256 hex digest of the request. `path` includes the query string as sent."""
    key = bytes.fromhex(secret)
    message = f"{method.upper()}\n{path}\n{timestamp}\n{hashlib.sha256(body).hexdigest()}"
    return hmac.new(key, message.encode("utf-8"), hashlib.sha256).hexdigest()


def verify(
    secret: str | None,
    method: str,
    path: str,
    body: bytes,
    timestamp_header: str | None,
    signature_header: str | None,
    now: float,
    window_s: int = SIGNATURE_WINDOW_S,
) -> bool:
    """True if the signature is valid and the timestamp is within the window. Never raises."""
    try:
        if not secret or not timestamp_header or not signature_header:
            return False
        if _TIMESTAMP_RE.fullmatch(timestamp_header) is None:
            return False
        timestamp = int(timestamp_header)
        if abs(timestamp - now) > window_s:
            return False
        expected = sign(secret, method, path, body, timestamp)
        return hmac.compare_digest(expected.encode("ascii"), signature_header.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def signed_request(
    secret: str,
    method: str,
    url: str,
    body: bytes | None = None,
    now: float | None = None,
) -> urllib.request.Request:
    """Request ready to send, signed with `secret`. The signed path is the one `url` sends."""
    timestamp = int(time.time() if now is None else now)
    target = urllib.parse.urlsplit(url)
    path = target.path or "/"
    if target.query:
        path += "?" + target.query
    headers = {
        "X-One-Timestamp": str(timestamp),
        "X-One-Signature": sign(secret, method, path, body or b"", timestamp),
    }
    if body is not None:
        headers["Content-Type"] = "application/json"
    return urllib.request.Request(url, data=body, headers=headers, method=method)
