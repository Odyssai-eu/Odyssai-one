"""Modele de decision : sonde du dossier et serveur `decision_serve.py` (`engine/vendor/decision/`).

Aucune logique de modele dans ce fichier : le format, le backend et les routes viennent de ce serveur.
"""

from __future__ import annotations

import collections
import http.client
import json
import os
import subprocess
import threading
import time
from pathlib import Path
from urllib.parse import urlsplit

from one.supervisor import KILL_WAIT_S, unkillable_message

DECISION_SERVE = Path(__file__).resolve().parents[1] / "vendor" / "decision" / "decision_serve.py"
# Lignes de sortie gardees pour le message d'erreur d'un serveur qui meurt ou ne charge pas.
TAIL_LINES = 20
POLL_S = 0.2
# Routes d'inference du serveur de decision, relayees telles quelles par `DecisionServer.forward`.
FORWARD_PATHS = ("/v1/systemone", "/v1/evaluate")
FORWARD_TIMEOUT_S = 600
# Type rendu quand le serveur de decision n'en envoie aucun.
DEFAULT_CONTENT_TYPE = "application/octet-stream"


# Backends dont le chargeur n'execute AUCUN code du dossier du modele : la confirmation de code de
# `/admin/load` ne s'y applique pas. `d3` : `D3MLX.__init__` n'appelle pas le constructeur amont (qui
# importe `d3_fast.py` du dossier) et charge le tokenizer sans `trust_remote_code` (verifie dans
# `engine/vendor/decision/d3/d3_mlx.py`). Les autres backends ne sont pas verifies : ils restent soumis
# a la confirmation.
NO_MODEL_CODE_BACKENDS = frozenset({"d3"})


class DecisionError(Exception):
    """Le serveur de decision n'a pas demarre (mort, erreur, delai, lancement impossible)."""


# Delai accorde aux lecteurs de sortie pour finir (EOF a la mort du processus) avant de rendre la main.
JOIN_S = 2


def _fermer(tube) -> None:
    """Ferme un tube de sous-processus. Sans effet s'il est absent, deja ferme ou casse."""
    if tube is None:
        return
    try:
        tube.close()
    except (OSError, ValueError):
        pass


def _failed(reason: str) -> dict:
    return {"ok": False, "error": reason}


def probe(python: str, model_dir: Path | str, script: Path = DECISION_SERVE, timeout_s: float = 20) -> dict:
    """Format du dossier, tel que le serveur vendorise le rend : `ok` vrai ou faux, avec `error`.

    Ne leve jamais : une sortie illisible, un code de sortie non nul, un delai depasse ou un interpreteur
    introuvable donnent `{"ok": false, "error": ...}`.
    """
    try:
        done = subprocess.run(
            [str(python), str(script), "--probe", str(model_dir)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return _failed(f"sonde du modèle : délai dépassé ({timeout_s} s)")
    except OSError as err:
        return _failed(f"sonde du modèle impossible à lancer : {err}")
    if done.returncode != 0:
        last = done.stderr.strip().splitlines()[-1:] or ["sans message"]
        return _failed(f"sonde du modèle : code de sortie {done.returncode} ({last[0]})")
    try:
        obj = json.loads(done.stdout)
    except ValueError:
        return _failed("sonde du modèle : sortie illisible")
    if not isinstance(obj, dict) or not isinstance(obj.get("ok"), bool):
        return _failed("sonde du modèle : réponse inattendue")
    return obj


class DecisionServer:
    """Un processus `decision_serve.py`. Etats : absent, loading, ready, stopping, error.

    Meme contrat que `Runner` pour l'`Engine` : `state`, `alive`, `returncode`, `queue_depth`, `last_tps`.
    """

    def __init__(
        self,
        python: str,
        model_dir: Path | str,
        port: int,
        name: str,
        script: Path = DECISION_SERVE,
        host: str = "127.0.0.1",
    ):
        self.python = str(python)
        self.model_dir = str(model_dir)
        self.port = port
        self.name = name
        self.script = Path(script)
        self.host = host
        self.state = "absent"
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.RLock()
        self._tail: collections.deque[str] = collections.deque(maxlen=TAIL_LINES)
        self._threads: list[threading.Thread] = []

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    @property
    def returncode(self) -> int | None:
        return None if self._proc is None else self._proc.poll()

    @property
    def queue_depth(self) -> int:
        return 0

    @property
    def last_tps(self) -> None:
        return None

    def start(self, timeout_s: float) -> dict:
        """Lance le serveur et attend `/health` a 200. Rend son JSON. Leve `DecisionError` sinon."""
        if self.alive:
            raise DecisionError("le serveur de décision tourne déjà")
        self.state = "loading"
        with self._lock:
            self._tail.clear()
        command = [
            self.python,
            str(self.script),
            "--model",
            self.model_dir,
            "--port",
            str(self.port),
            "--host",
            self.host,
            "--name",
            self.name,
        ]
        try:
            proc = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
                env=dict(os.environ),
            )
        except OSError as err:
            self.state = "error"
            raise DecisionError(f"le serveur de décision n'a pas pu être lancé : {err}") from err
        self._proc = proc
        self._threads = [
            threading.Thread(target=self._read, args=(proc.stdout,), daemon=True),
            threading.Thread(target=self._read, args=(proc.stderr,), daemon=True),
        ]
        for thread in self._threads:
            thread.start()

        deadline = time.monotonic() + timeout_s
        while True:
            if proc.poll() is not None:
                self.state = "error"
                raise DecisionError(f"le serveur de décision est mort avant d'être prêt\n{self._tail_text()}")
            answer = self._health()
            if answer is not None:
                status, body = answer
                if status == 200 and body.get("ok") is True:
                    self.state = "ready"
                    return body
                if status == 503 and body.get("error"):
                    self._kill(proc)
                    self.state = "error"
                    self._joindre()
                    raise DecisionError(str(body["error"]))
            if time.monotonic() >= deadline:
                self._kill(proc)
                self.state = "error"
                raise DecisionError(f"délai dépassé ({timeout_s} s) avant ready\n{self._tail_text()}")
            time.sleep(POLL_S)

    def forward(
        self,
        path: str,
        raw_body: bytes,
        content_type: str | None,
        timeout_s: float = FORWARD_TIMEOUT_S,
    ) -> tuple[int, str, bytes]:
        """Relaie `raw_body` tel quel a `POST <base_url><path>`. Rend (statut, Content-Type, corps).

        Un statut d'erreur du serveur de decision est rendu comme il vient, sans exception. Leve
        `DecisionError` si le serveur est injoignable, ne repond pas dans `timeout_s`, ou repond
        sans corps lisible. Leve `ValueError` pour une route qui n'est pas une route d'inference.
        """
        if path not in FORWARD_PATHS:
            raise ValueError(f"route de décision inconnue : {path!r}")
        parts = urlsplit(self.base_url)
        headers = {"Content-Length": str(len(raw_body))}
        if content_type:
            headers["Content-Type"] = content_type
        conn = http.client.HTTPConnection(parts.hostname, parts.port, timeout=timeout_s)
        try:
            conn.request("POST", path, body=raw_body, headers=headers)
            resp = conn.getresponse()
            body = resp.read()
            ctype = resp.getheader("Content-Type") or DEFAULT_CONTENT_TYPE
            return resp.status, ctype, body
        except (OSError, http.client.HTTPException) as err:
            raise DecisionError(f"serveur de décision injoignable ou muet : {err}") from err
        finally:
            conn.close()

    def stop(self, grace_s: float = 10) -> None:
        """Termine le processus : `terminate`, attente `grace_s`, puis `kill`. Sans effet sans processus."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            self.state = "absent"
            self._joindre()
            return
        self.state = "stopping"
        proc.terminate()
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                self.state = "error"
                raise DecisionError(unkillable_message(proc.pid)) from None
        self._joindre()
        self.state = "absent"

    def _read(self, stream) -> None:
        """Lit une sortie jusqu'a sa fin, en gardant les dernieres lignes. Mort d'un serveur pret : erreur.

        Le lecteur possede son tube : il le ferme a l'EOF, c'est-a-dire a la sortie du processus.
        """
        try:
            for line in stream:
                with self._lock:
                    self._tail.append(line)
        finally:
            _fermer(stream)
        with self._lock:
            if self.state == "ready" and self._proc is not None and self._proc.poll() is not None:
                self.state = "error"

    def _joindre(self) -> None:
        """Attend la fin des lecteurs, donc la fermeture de leurs tubes. A appeler hors `_lock`."""
        for thread in self._threads:
            thread.join(timeout=JOIN_S)

    def _tail_text(self) -> str:
        self._joindre()  # le processus est mort : les tubes se vident vite
        with self._lock:
            return "".join(self._tail)

    def _health(self) -> tuple[int, dict] | None:
        """GET /health : (statut, corps JSON), ou None si le serveur n'ecoute pas encore."""
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=2)
        try:
            conn.request("GET", "/health")
            resp = conn.getresponse()
            raw = resp.read()
        except (OSError, http.client.HTTPException):
            return None
        finally:
            conn.close()
        try:
            body = json.loads(raw)
        except ValueError:
            body = {}
        return resp.status, body if isinstance(body, dict) else {}

    @staticmethod
    def _kill(proc: subprocess.Popen[str]) -> None:
        """`terminate`, puis `kill`. Leve DecisionError si le processus survit a SIGKILL."""
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=KILL_WAIT_S)
            except subprocess.TimeoutExpired:
                raise DecisionError(unkillable_message(proc.pid)) from None
