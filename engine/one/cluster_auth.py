"""Appairage et signature des appels entre Macs de la grappe. Bibliotheque standard seule.

Le reseau local n'est pas chiffre : le secret de grappe ne circule jamais en clair. Il est etabli par un
echange Diffie-Hellman (RFC 3526, groupe 14) dont la cle est liee au code d'appairage affiche sur le master.
Ensuite, chaque appel entre Macs (`/cluster/*`) est signe avec ce secret (HMAC-SHA256, fenetre d'horodatage).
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

# Groupe 14 de la RFC 3526 : premier de 2048 bits (premier de Sophie Germain), generateur 2.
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
_SECRET_RE = re.compile(r"[0-9a-fA-F]{64}")  # SECRET_BYTES * 2 caracteres hexadecimaux


class JoinFailed(Exception):
    """L'appairage a echoue (reseau, refus du master, preuve invalide). Renvoyee en 502."""


class Pairing:
    """Code d'appairage unique, a usage unique, valable `CODE_TTL_S` secondes. Sur, entre threads."""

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
        """Tire un code de 8 chiffres. Remplace le precedent et remet le compteur d'echecs a zero."""
        code = f"{secrets.randbelow(10**8):08d}"
        with self._lock:
            self._code = code
            self._expires_at = self._now() + CODE_TTL_S
            self._failures = 0
        return code

    def active_code(self) -> str | None:
        """Le code actif, ou None s'il n'y en a pas (aucun, expire, consomme ou invalide)."""
        with self._lock:
            self._expire_locked()
            return self._code

    def check(self, code: str) -> bool:
        """Vrai si `code` est le code actif. Un echec compte ; au `MAX_FAILURES`-ieme, le code tombe."""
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
        """Compte un echec de preuve contre le code actif. Invalide le code au `MAX_FAILURES`-ieme."""
        with self._lock:
            self._expire_locked()
            if self._code is None:
                return
            self._failures += 1
            if self._failures >= MAX_FAILURES:
                self._invalidate_locked()

    def consume(self) -> None:
        """Usage unique : invalide le code. Appele quand un appairage aboutit."""
        with self._lock:
            self._invalidate_locked()


# --- Diffie-Hellman --------------------------------------------------------------------------------


def dh_keypair() -> tuple[int, int]:
    """Rend (privee, publique). La privee fait exactement 256 bits, tiree par `secrets`."""
    private = secrets.randbits(DH_PRIVATE_BITS) | (1 << (DH_PRIVATE_BITS - 1))
    return private, pow(G, private, P)


def parse_public(text: str) -> int:
    """Decode une cle publique DH en hexadecimal (prefixe 0x accepte). Leve ValueError si invalide."""
    if not isinstance(text, str) or _PUBLIC_RE.fullmatch(text) is None:
        raise ValueError("clé publique DH : hexadécimal attendu")
    value = int(text, 16)
    if not 2 <= value <= P - 2:
        raise ValueError("clé publique DH hors de l'intervalle [2, P-2]")
    return value


def dh_shared(private: int, peer_public: int) -> bytes:
    """Secret partage, en 256 octets gros-boutistes. Leve ValueError si `peer_public` est hors [2, P-2]."""
    if not isinstance(peer_public, int) or isinstance(peer_public, bool):
        raise ValueError("clé publique DH : entier attendu")
    if not 2 <= peer_public <= P - 2:
        raise ValueError("clé publique DH hors de l'intervalle [2, P-2]")
    return pow(peer_public, private, P).to_bytes(256, "big")


def session_key(shared: bytes, code: str, client_public: int, server_public: int) -> bytes:
    """Cle de session : lie le secret DH, le code d'appairage et les deux cles publiques."""
    material = (
        b"odyssai-one-join\0"
        + shared
        + code.encode("utf-8")
        + hex(client_public).encode("ascii")
        + hex(server_public).encode("ascii")
    )
    return hashlib.sha256(material).digest()


def proof(key: bytes, role: str) -> str:
    """Preuve de possession de la cle, par role : "client" ou "server"."""
    if role not in ("client", "server"):
        raise ValueError(f"rôle de preuve inconnu : {role!r}")
    return hmac.new(key, b"proof:" + role.encode("ascii"), hashlib.sha256).hexdigest()


def _seal_mask(key: bytes) -> bytes:
    return hmac.new(key, b"seal", hashlib.sha256).digest()


def seal(key: bytes, secret_hex: str) -> str:
    """Chiffre le secret (32 octets) par XOR avec un masque derive de la cle. Rend de l'hexadecimal."""
    if not _SECRET_RE.fullmatch(secret_hex):
        raise ValueError("secret de grappe : 64 caractères hexadécimaux attendus")
    raw = bytes.fromhex(secret_hex)
    return bytes(a ^ b for a, b in zip(raw, _seal_mask(key), strict=True)).hex()


def unseal(key: bytes, sealed: str) -> str:
    """Inverse de `seal`. Une autre cle rend un autre secret (sans erreur) : c'est la preuve qui protege."""
    if not isinstance(sealed, str) or not _SECRET_RE.fullmatch(sealed):
        raise ValueError("secret scellé : 64 caractères hexadécimaux attendus")
    raw = bytes.fromhex(sealed)
    return bytes(a ^ b for a, b in zip(raw, _seal_mask(key), strict=True)).hex()


def new_secret() -> str:
    """Secret de grappe : 32 octets aleatoires, en hexadecimal."""
    return secrets.token_hex(SECRET_BYTES)


# --- signature des appels ---------------------------------------------------------------------------


def sign(secret: str, method: str, path: str, body: bytes, timestamp: int) -> str:
    """HMAC-SHA256 hexadecimal de la requete. `path` inclut la chaine de requete telle qu'envoyee."""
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
    """Vrai si la signature est valide et l'horodatage dans la fenetre. Ne leve jamais."""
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
    """Requete prete a envoyer, signee avec `secret`. Le chemin signe est celui que `url` envoie."""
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
