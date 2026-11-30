"""Decouverte Bonjour des autres Macs du reseau local, via l'outil systeme `dns-sd`.

Aucune bibliotheque : `/usr/bin/dns-sd` en sous-processus. Les fonctions de lecture sont pures ; les classes
`Advertiser` (annonce de ce Mac) et `Browser` (liste des pairs) gerent leurs processus et leurs threads.
Le format lu est celui de `dns-sd` sur macOS ; les tests le rejouent via un faux `dns-sd`.
"""

from __future__ import annotations

import hashlib
import re
import socket
import subprocess
import threading

SERVICE = "_odyssai-one._tcp"
DNS_SD = "/usr/bin/dns-sd"
DOMAIN = "local"
STOP_GRACE_S = 2

# Ligne `Add`/`Rmv` de `dns-sd -B` : heure, action, drapeaux, interface, domaine, type, puis le nom d'instance
# (tout ce qui suit la colonne du type, espaces et parentheses compris).
# L'heure est cadree a droite : avant 10 h la ligne commence par un espace (` 0:29:42.406`).
_BROWSE_RE = re.compile(r"^\s*\S+\s+(Add|Rmv)\s+\d+\s+(\d+)\s+\S+\s+\S+\s+(.*?)\s*$")
# Ligne `can be reached at` de `dns-sd -L` : hote suivi du port, puis `(interface N)`.
_REACH_RE = re.compile(r"can be reached at (\S+):(\d+) ")
# Separateur TXT : un espace non precede d'une barre oblique inverse.
_TXT_SEP_RE = re.compile(r"(?<!\\) +")


def parse_browse_line(line: str) -> tuple[str, str, str] | None:
    """(`add`|`rmv`, interface, nom d'instance) pour une ligne `Add`/`Rmv` ; None pour toute autre ligne."""
    match = _BROWSE_RE.match(line.rstrip("\r\n"))
    if match is None:
        return None
    action, interface, name = match.groups()
    return action.lower(), interface, name


def _parse_txt(line: str) -> dict[str, str]:
    txt: dict[str, str] = {}
    for token in _TXT_SEP_RE.split(line.strip()):
        if not token:
            continue
        key, _, value = token.partition("=")
        txt[key] = value.replace("\\ ", " ")
    return txt


def _reach_entry(line: str) -> dict | None:
    """Entree `{host, port, txt}` (TXT encore vide) pour une ligne `can be reached at` ; None sinon."""
    match = _REACH_RE.search(line)
    if match is None:
        return None
    host, port = match.group(1), int(match.group(2))
    return {"host": host.removesuffix("."), "port": port, "txt": {}}


class _LecteurBlocs:
    """Decoupe la sortie de `dns-sd -L` en blocs, ligne a ligne.

    Un bloc = une ligne `can be reached at`, puis la ligne qui la complete : la ligne TXT (indentee d'un
    espace), ou toute autre ligne, ce qui donne un TXT vide. Le bloc n'est rendu que quand cette ligne
    arrive. Une ligne `can be reached at` suivie d'une autre `can be reached at` est un bloc a TXT vide,
    et la seconde ligne ouvre le bloc suivant (elle n'est pas perdue).
    """

    def __init__(self) -> None:
        self._attente: dict | None = None

    def en_attente(self) -> dict | None:
        """Bloc dont la ligne qui le complete n'est pas encore lue, ou None."""
        return self._attente

    def donner(self, line: str) -> dict | None:
        """Passe une ligne ; rend le bloc qu'elle complete, ou None."""
        line = line.rstrip("\r\n")
        rendu = None
        if self._attente is not None:
            rendu = self._attente
            self._attente = None
            if line.startswith(" "):
                rendu["txt"] = _parse_txt(line)
                return rendu
            # Pas de ligne TXT : bloc complet, TXT vide. La ligne courante est traitee ci-dessous.
        entree = _reach_entry(line)
        if entree is not None:
            self._attente = entree
        return rendu


def parse_resolve_block(lines: list[str]) -> dict | None:
    """Premiere resolution de la sortie de `dns-sd -L` : hote, port, TXT. None si aucune.

    La ligne TXT est la ligne qui suit `can be reached at`, indentee d'un espace. Absente : TXT vide.
    Une `can be reached at` en derniere ligne de la liste compte avec un TXT vide.
    """
    lecteur = _LecteurBlocs()
    for line in lines:
        bloc = lecteur.donner(line)
        if bloc is not None:
            return bloc
    return lecteur.en_attente()


def ipv4_host(host: str) -> str:
    """Adresse IPv4 du pair `host`, ou `host` tel quel s'il n'en a pas.

    Un nom Bonjour (`X.local`) porte une dizaine d'adresses IPv6 avant son IPv4, et le serveur n'ecoute
    qu'en IPv4 : par le nom, chaque adresse IPv6 est refusee apres une seconde (8 s mesurees le 2026-11-30,
    pour un sondage qui abandonne a 3 s). Tout appel vers un pair passe donc par cette adresse.
    """
    try:
        found = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    except OSError:
        return host
    return found[0][4][0] if found else host


def txt_args(txt: dict) -> list[str]:
    """Arguments `k=v` pour la ligne de commande de `dns-sd -R`, cles triees. Valeur None : vide."""
    return [f"{key}={'' if txt[key] is None else txt[key]}" for key in sorted(txt)]


def cluster_tag(secret: str | None) -> str:
    """Huit premiers caracteres hexadecimaux du SHA-256 du secret. Vide sans secret."""
    if not secret:
        return ""
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()[:8]


def _fermer(tube) -> None:
    """Ferme un tube de sous-processus. Sans effet s'il est absent, deja ferme ou casse."""
    if tube is None:
        return
    try:
        tube.close()
    except (OSError, ValueError):
        pass


def _stop_process(proc: subprocess.Popen[str]) -> None:
    """Termine un processus : `terminate`, deux secondes, puis `kill`. Toujours attendu (pas de zombie)."""
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=STOP_GRACE_S)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Advertiser:
    """Annonce ce Mac par `dns-sd -R`. Un processus par annonce ; l'arret le retire du reseau."""

    def __init__(self, name: str, port: int, txt: dict, dns_sd: str = DNS_SD):
        self.name = name
        self.port = port
        self.txt = dict(txt)
        self.dns_sd = dns_sd
        self.error: str | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._running = False

    @property
    def alive(self) -> bool:
        with self._lock:
            return self._proc is not None and self._proc.poll() is None

    def _command(self) -> list[str]:
        return [self.dns_sd, "-R", self.name, SERVICE, DOMAIN, str(self.port), *txt_args(self.txt)]

    def start(self) -> None:
        """Lance l'annonce. Sans effet si elle tourne deja. `dns-sd` absent : `error`, rien leve."""
        with self._lock:
            self._running = True
            if self._proc is not None and self._proc.poll() is None:
                return
            self._spawn()

    def _spawn(self) -> None:
        """Lance le processus d'annonce. A appeler sous `_lock`."""
        try:
            self._proc = subprocess.Popen(
                self._command(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except OSError as err:
            self._proc = None
            self.error = f"dns-sd introuvable ou non lancable : {err}"

    def stop(self) -> None:
        """Retire l'annonce : termine le processus. Sans effet si rien ne tourne."""
        with self._lock:
            self._running = False
            if self._proc is not None:
                _stop_process(self._proc)
                self._proc = None

    def update(self, txt: dict) -> None:
        """Nouveau TXT. Si l'annonce tourne et que le TXT change, relance avec le nouveau TXT."""
        with self._lock:
            new = dict(txt)
            if new == self.txt:
                return
            self.txt = new
            if not self._running:
                return
            if self._proc is not None:
                _stop_process(self._proc)
                self._proc = None
            self._spawn()


class _Resolution:
    """Une resolution en cours : son processus `dns-sd -L`, et le nom qu'elle resout."""

    def __init__(self, name: str):
        self.name = name
        self.proc: subprocess.Popen[str] | None = None
        self.cancelled = False


class Browser:
    """Liste les pairs annonces. Un pair = un nom d'instance, present tant qu'une interface l'annonce.

    La resolution d'un pair reste ouverte tant qu'il est annonce : chaque bloc `dns-sd -L` complet remplace
    son entree (hote, port, TXT), si bien qu'un TXT change est relu. `resolve_timeout_s` est conserve pour
    les appelants mais sans effet : rien ne coupe plus la resolution sur un delai.
    """

    def __init__(
        self,
        own_name: str | None = None,
        dns_sd: str = DNS_SD,
        resolve_timeout_s: float = 3.0,
    ):
        self.own_name = own_name
        self.dns_sd = dns_sd
        self.resolve_timeout_s = resolve_timeout_s
        self.error: str | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._counts: dict[str, int] = {}
        self._resolutions: set[_Resolution] = set()
        self._peers: dict[str, dict] = {}
        self._stopped = False
        self._resolve_threads: list[threading.Thread] = []

    def start(self) -> None:
        """Lance la recherche et son thread lecteur. `dns-sd` absent : `error`, `peers()` reste vide."""
        try:
            proc = subprocess.Popen(
                [self.dns_sd, "-B", SERVICE, DOMAIN],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
        except OSError as err:
            self.error = f"dns-sd introuvable ou non lancable : {err}"
            return
        with self._lock:
            self._proc = proc
        self._thread = threading.Thread(target=self._read_browse, args=(proc,), daemon=True)
        self._thread.start()

    def peers(self) -> list[dict]:
        """Pairs resolus, tries par nom, sans `own_name`. Un pair vu mais non resolu n'apparait pas."""
        with self._lock:
            return [dict(self._peers[name]) for name in sorted(self._peers) if name != self.own_name]

    def _read_browse(self, proc: subprocess.Popen[str]) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                parsed = parse_browse_line(line)
                if parsed is None:
                    continue
                action, _interface, name = parsed
                if action == "add":
                    self._add(name)
                else:
                    self._remove(name)
        finally:
            _fermer(proc.stdout)  # le lecteur possede son tube : il le ferme a l'EOF

    def _add(self, name: str) -> None:
        with self._lock:
            if self._stopped:
                return
            count = self._counts.get(name, 0) + 1
            self._counts[name] = count
            if count != 1 or name == self.own_name:
                return
            resolution = _Resolution(name)
            self._resolutions.add(resolution)
        thread = threading.Thread(target=self._resolve, args=(resolution,), daemon=True)
        with self._lock:
            self._resolve_threads = [t for t in self._resolve_threads if t.is_alive()] + [thread]
        thread.start()

    def _remove(self, name: str) -> None:
        with self._lock:
            count = self._counts.get(name, 0)
            if count == 0:
                return
            if count > 1:
                self._counts[name] = count - 1
                return
            del self._counts[name]
            self._peers.pop(name, None)
            for resolution in [r for r in self._resolutions if r.name == name]:
                resolution.cancelled = True
                self._resolutions.discard(resolution)
                if resolution.proc is not None:
                    _stop_process(resolution.proc)

    def _resolve(self, resolution: _Resolution) -> None:
        """Lance `dns-sd -L` pour un nom et lit ses blocs jusqu'a sa fin.

        Le processus vit tant que le pair est annonce : `_remove` ou `stop` le tuent, ce qui termine la
        lecture. Ce thread possede son tube : il le ferme a la sortie.
        """
        with self._lock:
            if self._stopped or resolution.cancelled:
                self._resolutions.discard(resolution)
                return
            try:
                proc = subprocess.Popen(
                    [self.dns_sd, "-L", resolution.name, SERVICE, DOMAIN],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.DEVNULL,
                    text=True,
                    bufsize=1,
                )
            except OSError as err:
                self.error = f"dns-sd introuvable ou non lancable : {err}"
                self._resolutions.discard(resolution)
                return
            resolution.proc = proc
        assert proc.stdout is not None
        lecteur = _LecteurBlocs()
        try:
            for line in proc.stdout:
                bloc = lecteur.donner(line)
                if bloc is not None:
                    self._publier(resolution, bloc)
        finally:
            _fermer(proc.stdout)  # le thread possede son tube : il le ferme a sa sortie
            _stop_process(proc)  # sans effet si le processus est deja sorti ; evite le zombie
            with self._lock:
                self._resolutions.discard(resolution)

    def _publier(self, resolution: _Resolution, bloc: dict) -> None:
        """Remplace l'entree du pair par ce bloc complet, sauf resolution annulee ou pair parti."""
        with self._lock:
            if resolution.cancelled or self._stopped:
                return
            if self._counts.get(resolution.name, 0) > 0:
                self._peers[resolution.name] = {"name": resolution.name, **bloc}

    def stop(self) -> None:
        """Arrete la recherche et toute resolution en cours. Aucun processus `dns-sd` ne survit."""
        with self._lock:
            self._stopped = True
            proc = self._proc
            self._proc = None
            resolutions = list(self._resolutions)
            self._resolutions.clear()
            threads = list(self._resolve_threads)
            self._resolve_threads.clear()
        for resolution in resolutions:
            resolution.cancelled = True
            if resolution.proc is not None:
                _stop_process(resolution.proc)
        if proc is not None:
            _stop_process(proc)
        if self._thread is not None:
            self._thread.join(STOP_GRACE_S)
        for thread in threads:
            thread.join(STOP_GRACE_S)
