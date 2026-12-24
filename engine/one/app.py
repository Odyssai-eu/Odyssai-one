"""Etat partage du serveur : runner courant, modele charge, derniere erreur, journal. Aucun code HTTP ici."""

from __future__ import annotations

import hmac
import http.client
import ipaddress
import json
import os
import re
import secrets
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from one import VERSION, decision, discovery, models, neutrino, splash, sync_master, sysinfo
from one.activity import Activity
from one.cluster_auth import (
    JoinFailed,
    Pairing,
    dh_keypair,
    dh_shared,
    new_secret,
    parse_public,
    proof,
    seal,
    session_key,
    unseal,
)
from one.config import MODES, ROLES, Config
from one.config import save as write_config
from one.decision import NO_MODEL_CODE_BACKENDS, DecisionError, DecisionServer
from one.dispatch import Dispatcher
from one.download import DownloadBusy, Downloads, _default_free
from one.replicas import Fleet, Registry
from one.supervisor import (
    Runner,
    RunnerError,
    drafter_runner_command,
    embed_runner_command,
    neutrino_runner_command,
    runner_command,
    splash_runner_command,
)
from one.sync_replica import Puller
from one.tokens import FILE_NAME as TOKENS_NAME
from one.tokens import TokenMeter

# Cles de la configuration jamais exposees par `public_config`.
SECRET_KEYS = ("api_key", "cluster_secret")

# Registre du code approuve : {chemin resolu du modele: empreinte du code}, a cote de la configuration.
TRUSTED_CODE_NAME = "trusted-code.json"

LOADED_STATES = ("ready", "busy")

# Adresses d'ecoute : publier = toutes les interfaces ; sinon boucle locale seule.
PUBLISHED_HOST = "0.0.0.0"
LOCAL_HOST = "127.0.0.1"

# Valeur par defaut de `update_config` : reglage absent de la requete (distinct de None, qui efface).
_UNSET: Any = object()


def is_loopback(host: str) -> bool:
    """Vrai pour une adresse de bouclage IPv4 ou IPv6, y compris ::ffff:127.x.x.x."""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_loopback


def local_ip() -> str:
    """Adresse IPv4 de la machine sur le reseau local. Aucun paquet emis : un UDP connecte suffit."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class Busy(Exception):
    """Un chargement est en cours, et l'action demandee doit attendre. Renvoyee en 409."""


class TooLarge(Exception):
    """Le modele ne tient pas dans la RAM du Mac (sans `force`). Renvoyee en 422."""

    def __init__(self, size_bytes: int, ram_bytes: int):
        super().__init__(f"modele trop gros pour la RAM : {size_bytes} o, RAM {ram_bytes} o")
        self.size_bytes = size_bytes
        self.ram_bytes = ram_bytes


class Stopped(Exception):
    """Le serveur est arrete (POST /admin/stop) : plus d'inference. Renvoyee en 503."""


class UntrustedCode(Exception):
    """Le modele contient du code Python non approuve. Renvoyee en 428.

    `files` : les `*.py` du modele, ou liste vide si seul un `auto_map` de configuration demande le code.
    """

    def __init__(self, files: list[str]):
        super().__init__("code de modèle non approuvé : confirmation requise (allow_code)")
        self.files = files


class PairingClosed(Exception):
    """Aucun code d'appairage actif sur ce master. Renvoyee en 403 (`pairing_closed`)."""


class BadSession(Exception):
    """Session d'appairage inconnue ou expiree. Renvoyee en 403 (`bad_session`)."""


class BadCode(Exception):
    """Preuve du replica fausse : le code d'appairage est mauvais. Renvoyee en 403 (`bad_code`)."""


class LoadRefused(Exception):
    """Le chargement est refuse pour une raison de format ou de mode. Renvoyee en 422 avec `type`."""

    type = "load_refused"


class NotADecisionModel(LoadRefused):
    """Mode decision : le dossier n'est pas un modele de decision reconnu."""

    type = "not_a_decision_model"


class FormatNeedsTorch(LoadRefused):
    """Mode decision : le format exige PyTorch, qui n'est pas embarque."""

    type = "format_needs_torch"


class DecisionBackendMissing(LoadRefused):
    """Mode decision : l'interpreteur qui porte les paquets du backend n'est pas configure."""

    type = "decision_backend_not_installed"


class DrafterBackendMissing(LoadRefused):
    """Modele avec drafter (`drafter/config.json`) : l'interpreteur qui porte mlx-vlm n'est pas configure."""

    type = "drafter_backend_not_installed"


class EmbeddingsBackendMissing(LoadRefused):
    """Modele d'embeddings : l'interpreteur qui porte mlx-vlm n'est pas configure."""

    type = "embeddings_backend_not_installed"


class EmbeddingsModelIncomplete(LoadRefused):
    """Modele d'embeddings sans le config.json d'un de ses modules de pooling : refuse."""

    type = "embeddings_model_incomplete"


class EmbeddingsNotLoaded(RunnerError):
    """Aucun modele d'embeddings pret : renvoyee en 503 (`no_model_loaded`)."""


class DecisionModelNeedsDecisionMode(LoadRefused):
    """Modele de decision charge hors du mode decision : refuse."""

    type = "decision_model_needs_decision_mode"


class CompressedTensorsRefused(LoadRefused):
    """Checkpoint compressed-tensors (format vLLM) d'une famille que le runner MLX ne decode pas : refuse."""

    type = "compressed_tensors_refused"


class SplashRecipeRefused(LoadRefused):
    """Recette `splash.json` du modele fausse, ou modele sans poids locaux (Splash seul) sans Splash."""

    type = "splash_recipe_refused"


class NeutrinoEngineMissing(LoadRefused):
    """Modele Neutrino-2 sans le moteur fermion sur ce Mac : refuse."""

    type = "neutrino_engine_missing"


class DecisionModelLoaded(Exception):
    """Inference de generation demandee en mode decision (modele charge ou non). Renvoyee en 400."""


class NotInDecisionMode(Exception):
    """Route de decision demandee hors du mode decision. Renvoyee en 400 `not_in_decision_mode`."""


# Port du serveur de decision : celui du serveur Odyssai-one plus cet ecart.
DECISION_PORT_OFFSET = 1
# Jeux de paquets qu'on ne sait pas servir : PyTorch n'est pas embarque.
TORCH_INSTALLS = ("julia", "clm")
# Variable d'environnement : interpreteur qui porte mlx-vlm (backends d1, clef, d3, vela3).
PYTHON_MLXVLM_ENV = "ODYSSAI_ONE_PYTHON_MLXVLM"


# Bloc `activity` au repos : toujours present dans `/admin/state`, meme sans runner.
ACTIVITY_REPOS = {"active": 0, "waiting": 0, "prefill": None, "decode_tokens": 0, "tps": None}


def _default_decision_factory(python: str, model_dir: str, port: int, name: str) -> DecisionServer:
    return DecisionServer(python, model_dir, port, name)


# Sessions d'appairage cote master : duree de vie, et nombre maximal gardes en memoire.
JOIN_SESSION_TTL_S = 30.0
JOIN_SESSIONS_MAX = 8
# Nom d'hote ou adresse IPv4 : le master se joint par `hote:port`, en http simple.
_MASTER_HOST_RE = re.compile(r"[A-Za-z0-9.\-]+")


@dataclass
class JoinSession:
    """Etat cote master d'un appairage en cours, entre `join/start` et `join/finish`."""

    private: int
    public_server: int
    public_client: int
    expires_at: float


def _split_master(master: str) -> tuple[str, int]:
    """`hote:port` -> (hote, port). Leve ValueError si la forme n'est pas celle-la."""
    host, sep, port_text = master.rpartition(":")
    if not sep or _MASTER_HOST_RE.fullmatch(host) is None or not port_text.isdigit():
        raise ValueError("master : forme hôte:port attendue")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise ValueError(f"master : port invalide : {port}")
    return host, port


def _refusal_message(err: urllib.error.HTTPError) -> str:
    """Message lisible d'une reponse d'erreur du master. Jamais le corps brut."""
    try:
        obj = json.loads(err.read().decode("utf-8"))
        kind = obj["error"]["type"]
    except (OSError, ValueError, KeyError, TypeError):
        kind = "inconnu"
    return f"le master a refusé l'appairage (HTTP {err.code}, {kind})"


def _post_json(url: str, payload: dict, timeout_s: float) -> dict:
    """POST JSON non signe vers le master. Toute erreur reseau, refus ou reponse invalide : JoinFailed."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as err:
        raise JoinFailed(_refusal_message(err)) from None
    except (OSError, http.client.HTTPException) as err:
        raise JoinFailed(f"master injoignable : {err}") from None
    try:
        obj = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise JoinFailed("réponse du master illisible") from None
    if not isinstance(obj, dict):
        raise JoinFailed("réponse du master illisible")
    return obj


def _default_runner_factory(path: str) -> Runner:
    return Runner(*runner_command(sys.executable, path))


def _default_batch_runner_factory(path: str) -> Runner:
    return Runner(*runner_command(sys.executable, path, batch=True))


def _default_drafter_runner_factory(python: str, path: str, draft: str | None) -> Runner:
    return Runner(*drafter_runner_command(python, path, draft))


def _default_embed_runner_factory(python: str, path: str) -> Runner:
    return Runner(*embed_runner_command(python, path))


def _default_splash_runner_factory(path: str, model_id: str, target: splash.SplashTarget) -> Runner:
    return Runner(
        *splash_runner_command(
            sys.executable,
            path,
            model_id,
            target.launcher,
            target.draft_dir,
            cache_dir=splash.default_cache_dir(),
            cache_size=splash.default_cache_size(),
            slots=target.slots,
        )
    )


def _default_neutrino_runner_factory(path: str, model_id: str, target: neutrino.NeutrinoTarget) -> Runner:
    return Runner(
        *neutrino_runner_command(
            sys.executable,
            path,
            model_id,
            target.launcher,
            target.weights,
            target.draft,
            neutrino.default_home(),
        )
    )


def _models_dir_path(raw: Any) -> Path:
    """Chemin demande pour le dossier des modeles : une chaine, absolue apres `~`, pas un fichier.

    Ne touche pas au disque. Leve ValueError (message pour le client).
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("models_dir : une chaîne de caractères attendue")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ValueError(f"models_dir : chemin absolu attendu (ou commençant par ~) : {raw}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"models_dir : {path} existe et n'est pas un dossier")
    return path


def _create_models_dir(path: Path) -> None:
    """Cree le dossier des modeles s'il manque, et verifie qu'il est inscriptible. Leve ValueError."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        raise ValueError(f"models_dir : création impossible : {path} ({err})") from None
    if not os.access(path, os.W_OK):
        raise ValueError(f"models_dir : dossier non inscriptible : {path}")


class Engine:
    def __init__(
        self,
        config: Config,
        runner: Runner | None = None,
        model_id: str | None = None,
        runner_factory: Callable[[str], Runner] | None = None,
        load_timeout_s: float = 600.0,
        ram_bytes: Callable[[], int] | None = None,
        config_path: Path | None = None,
        model_path: str | None = None,
        dns_sd: str | None = None,
        node_name: str | None = None,
        replica_interval_s: float = 5.0,
        fleet_sync_poll_s: float = 1.0,
        fleet_load_timeout_s: float = 600.0,
        relay_timeout_s: float = 600.0,
        decision_pythons: dict[str, str] | None = None,
        decision_factory: Callable[[str, str, int, str], DecisionServer] | None = None,
        decision_probe: Callable[[str], dict] | None = None,
        drafter_runner_factory: Callable[[str, str, str | None], Runner] | None = None,
        embed_runner_factory: Callable[[str, str], Runner] | None = None,
        batch_runner_factory: Callable[[str], Runner] | None = None,
        splash_runner_factory: Callable[[str, str, splash.SplashTarget], Runner] | None = None,
        splash_resolver: Callable[[Path, Path], splash.SplashTarget | None] | None = None,
        neutrino_runner_factory: Callable[[str, str, neutrino.NeutrinoTarget], Runner] | None = None,
        neutrino_resolver: Callable[[Path], neutrino.NeutrinoTarget | None] | None = None,
    ):
        self.config = config
        # Fichier ou la configuration est ecrite. None : rien n'est ecrit sur disque.
        self.config_path = config_path
        # Telechargements de modeles, dans le dossier des modeles (reception depuis le master, mode replica).
        # Un modele installe avec du code est inscrit au registre de confiance avant que l'installation ne
        # soit `done`.
        self.downloads = Downloads(config.models_dir, on_installed=self._trust_installed)
        # Reception d'un modele du master (mode replica). Le meme `downloads` : un transfert a la fois.
        self.puller = Puller(self.downloads, secret=lambda: self.config.cluster_secret)
        # Adresse reelle du serveur, posee par `make_server`. None tant qu'aucun serveur n'existe.
        self.listen_host: str | None = None
        self.listen_port: int | None = None
        self._bound_config: tuple[str, int] = (config.host, config.port)
        self.runner = runner
        self.model_id = model_id
        # Dossier absolu du modele charge : son nom porte le nom du modele, meme quand l'id est une empreinte.
        self.model_path = model_path
        # Vrai quand le modele charge tourne sur le runner mlx-vlm et lit les images (`vision_config`).
        self.vision = False
        self.error: str | None = None
        self.runner_factory = runner_factory or _default_runner_factory
        # Modele avec drafter ou vision : runner mlx-vlm (python, dossier du modele, dossier drafter ou None).
        self._drafter_runner_factory = drafter_runner_factory or _default_drafter_runner_factory
        # Lot continu : runner mlx-lm en mode lot, pour un modele de conversation (drafter ignore).
        self._batch_runner_factory = batch_runner_factory or _default_batch_runner_factory
        # Moteur externe Splash : auto-detecte en production ; desactive si un test injecte ses fabriques.
        self._splash_runner_factory = splash_runner_factory or _default_splash_runner_factory
        if splash_resolver is not None:
            self._splash_resolver = splash_resolver
        elif splash_runner_factory is None and (
            runner_factory is not None
            or drafter_runner_factory is not None
            or batch_runner_factory is not None
        ):
            self._splash_resolver = lambda _path, _models_dir: None
        else:
            self._splash_resolver = lambda path, models_dir: splash.resolve_target(path, models_dir)
        # Moteur externe Neutrino-2 (fermion) : meme regle que Splash, resolu avant lui.
        self._neutrino_runner_factory = neutrino_runner_factory or _default_neutrino_runner_factory
        if neutrino_resolver is not None:
            self._neutrino_resolver = neutrino_resolver
        elif neutrino_runner_factory is None and (
            runner_factory is not None
            or drafter_runner_factory is not None
            or batch_runner_factory is not None
        ):
            self._neutrino_resolver = lambda _path: None
        else:
            self._neutrino_resolver = lambda path: neutrino.resolve_target(path)
        self.load_timeout_s = load_timeout_s
        self._ram_bytes = ram_bytes or models.ram_bytes
        self.activity = Activity()
        # Jetons servis par ce noeud : depuis le chargement, et total garde a cote de la configuration.
        self.tokens = TokenMeter(config_path.parent / TOKENS_NAME if config_path is not None else None)
        if isinstance(runner, Runner):
            runner.on_done = self.tokens.count_done
        self.started_at = time.monotonic()
        self.accepting = True
        self._lock = threading.RLock()
        self._loading = False
        # Appels de decision relayes en cours : comptes dans `state()["queue"]`.
        self._decide_pending = 0
        self._thread: threading.Thread | None = None
        # Registre de confiance : {chemin resolu: empreinte approuvee}. Lu du disque au demarrage.
        self._trusted: dict[str, str] = self._read_trusted()
        # Decouverte Bonjour (mode replica seulement) : chemin de `dns-sd`, nom annonce, et les deux
        # processus une fois lances. None tant que la decouverte ne tourne pas.
        self._dns_sd = dns_sd or discovery.DNS_SD
        self._node_name = node_name or socket.gethostname().removesuffix(".local")
        self.advertiser: discovery.Advertiser | None = None
        self.browser: discovery.Browser | None = None
        # Appairage cote master : code actif, et sessions `join/start` en attente de `join/finish`.
        self.pairing = Pairing()
        self.join_sessions: dict[str, JoinSession] = {}
        # Replicas de la grappe, vus du master. Le sondage ne tourne que si `_sync_polling` le decide.
        # Lambdas : `peers` et le secret sont relus a chaque tour (un test peut remplacer `peers`).
        self.replicas = Registry(
            peers=lambda: self.peers(),
            secret=lambda: self.config.cluster_secret,
            interval_s=replica_interval_s,
            on_round=lambda: self.fleet.reconcile(),
        )
        # Pousse le modele charge vers les replicas (role master seulement, voir `_load_worker`).
        self.fleet = Fleet(
            self.replicas,
            secret=lambda: self.config.cluster_secret,
            master_port=lambda: self.listen_port,
            sync_poll_s=fleet_sync_poll_s,
            load_timeout_s=fleet_load_timeout_s,
        )
        # Repartit l'inference entre le runner local et les replicas prets (voir `dispatching`).
        self.dispatcher = Dispatcher(self.replicas.list, lambda: self.loaded(), local_slots=self.runner_slots)
        # Delai de lecture entre deux blocs relayes depuis un replica (la connexion a son propre delai).
        self.relay_timeout_s = relay_timeout_s
        # Modeles de decision : interpreteur par jeu de paquets (`install` de la sonde), fabrique du serveur,
        # et sonde du dossier. Les defauts lisent l'environnement ici, pas au moment du chargement.
        if decision_pythons is None:
            decision_pythons = {"mlx": sys.executable}
            mlxvlm = os.environ.get(PYTHON_MLXVLM_ENV)
            if mlxvlm:
                decision_pythons["mlxvlm"] = mlxvlm
        self.decision_pythons = decision_pythons
        self._decision_factory = decision_factory or _default_decision_factory
        self._decision_probe = decision_probe or (lambda path: decision.probe(sys.executable, path))
        # Modele d'embeddings : un second processus (superviseur ordinaire), a cote du chat. Local seulement.
        self._embed_runner_factory = embed_runner_factory or _default_embed_runner_factory
        self.embedder: Runner | None = None
        self.embeddings_id: str | None = None
        self.embeddings_path: str | None = None
        self.embeddings_error: str | None = None
        self._embed_loading = False
        self._embed_thread: threading.Thread | None = None

    @property
    def node_name(self) -> str:
        return self._node_name

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    def loaded(self) -> bool:
        return self.runner is not None and self.model_id is not None and self.runner.state in LOADED_STATES

    @property
    def kind(self) -> str | None:
        """`decision` pour un serveur de decision, `chat` pour un runner de generation, None sans modele."""
        if self.runner is None:
            return None
        return "decision" if isinstance(self.runner, DecisionServer) else "chat"

    def dispatching(self) -> bool:
        """Vrai si ce Mac repartit l'inference entre son runner et ses replicas (master, replica, secret)."""
        config = self.config
        return config.role == "master" and config.mode == "replica" and bool(config.cluster_secret)

    def think_model(self) -> str | None:
        """Nom servant a choisir les balises think : le chemin du modele, sinon son id."""
        return self.model_path or self.model_id

    def models(self) -> list[dict]:
        items: list[dict] = []
        if self.loaded():
            entry = {"id": self.model_id, "object": "model", "owned_by": "odyssai-one", "vision": self.vision}
            if self.kind == "decision":
                entry["kind"] = "decision"
            items.append(entry)
        if self._embedder_ready():
            items.append(
                {"id": self.embeddings_id, "object": "model", "owned_by": "odyssai-one", "kind": "embeddings"}
            )
        return items

    def _embedder_ready(self) -> bool:
        return (
            self.embedder is not None
            and self.embedder.state in LOADED_STATES
            and self.embeddings_id is not None
        )

    def runner_slots(self) -> int:
        """Requetes que le runner mene de front (1 sans runner)."""
        slots = getattr(self.runner, "slots", 1)
        return slots if type(slots) is int and slots >= 1 else 1

    def state(self) -> dict:
        runner = self.runner
        return {
            "version": VERSION,
            "mode": self.config.mode,
            "server": "running" if self.accepting else "stopped",
            "runner": runner.state if runner is not None else "absent",
            "kind": self.kind,
            "model": self.model_id,
            "vision": self.vision,
            "queue": (runner.queue_depth if runner is not None else 0) + self._decide_pending,
            "slots": self.runner_slots(),
            "tps": runner.last_tps if runner is not None else None,
            "error": self.error or (runner.error if isinstance(runner, Runner) else None),
            "restart_required": self.restart_required(),
            "endpoint": self.endpoint(),
            "cluster": discovery.cluster_tag(self.config.cluster_secret),
            "role": self.config.role,
            "targets": self.dispatcher.targets() if self.dispatching() else [],
            "drafter": self._drafter_state(runner),
            "embeddings": self._embeddings_state(),
            "batch": self._batch_state(runner),
            "activity": self._activity_state(runner),
        }

    # Champs de `state()` montres a un tableau de bord distant : ni etiquette de grappe, ni adresse.
    STATUS_FIELDS = (
        "version", "mode", "role", "server", "runner", "kind", "model", "vision", "queue", "tps", "error",
        "drafter", "embeddings", "batch", "activity", "targets",
    )  # fmt: skip

    def status(self) -> dict:
        """`GET /v1/status` : l'etat utile a distance, plus le build, la memoire et l'age du serveur."""
        state = self.state()
        return {
            **{name: state[name] for name in self.STATUS_FIELDS},
            # Jetons de chaque replica connu, qu'il serve ou non en ce moment, tels que le master les a lus
            # au dernier sondage : un tableau de bord n'a pas a joindre les replicas lui-meme.
            "replicas": [
                {"name": view["name"], "tokens": view.get("tokens")} for view in self.replicas.list()
            ],
            "build": sysinfo.build(),
            "memory": sysinfo.memory(),
            "tokens": self.tokens.state(),
            # Nom de la machine : un tableau de bord qui la voit sous deux adresses la compte une fois.
            "host": self.node_name,
            "uptime_s": round(time.monotonic() - self.started_at),
        }

    @staticmethod
    def _activity_state(runner: Runner | DecisionServer | None) -> dict:
        """`activity` du runner de conversation ; bloc de repos sans runner ou avec un serveur de decision."""
        if isinstance(runner, Runner):
            return runner.activity
        return dict(ACTIVITY_REPOS)

    def _batch_state(self, runner: Runner | DecisionServer | None) -> bool:
        """Mode lot du runner de conversation charge ; faux sans runner de conversation."""
        if runner is None or isinstance(runner, DecisionServer):
            return False
        return runner.batch

    def _embeddings_state(self) -> dict | None:
        """Etat du modele d'embeddings, ou None sans processus ni erreur."""
        if self.embedder is None and self.embeddings_error is None:
            return None
        state = self.embedder.state if self.embedder is not None else "error"
        # Requetes en cours (actives + en file) : 0 sans processus.
        activity = self.embedder.activity if self.embedder is not None else None
        active = activity["active"] + activity["waiting"] if activity is not None else 0
        return {
            "model": self.embeddings_id,
            "state": state,
            "error": self.embeddings_error,
            "active": active,
        }

    @staticmethod
    def _drafter_state(runner: Runner | None) -> dict | None:
        """`drafter` de l'evenement `ready` du runner charge, ou None (pas de drafter, ou pas encore pret)."""
        if runner is None or runner.state not in LOADED_STATES:
            return None
        ready = getattr(runner, "ready", None)
        if not isinstance(ready, dict):
            return None
        drafter = ready.get("drafter")
        return drafter if isinstance(drafter, dict) else None

    def cluster_state(self) -> dict:
        """Etat servi aux autres Macs : `state()` plus disque libre et RAM. Ni clé ni secret."""
        return {
            **self.state(),
            "free_disk_bytes": _default_free(self.config.models_dir),
            "ram_bytes": self.ram_bytes(),
            "tokens": self.tokens.state(),
        }

    def bound(self, host: str, port: int) -> None:
        """Note l'adresse d'ecoute reelle et la configuration du moment : `restart_required` compare
        la configuration a ce qu'elle etait au demarrage, pas a l'adresse (qui peut venir de `--port`)."""
        self.listen_host, self.listen_port = host, port
        self._bound_config = (self.config.host, self.config.port)

    def restart_required(self) -> bool:
        """Vrai si l'hote ou le port de la configuration a change depuis le demarrage du serveur."""
        if self.listen_host is None or self.listen_port is None:
            return False
        return (self.config.host, self.config.port) != self._bound_config

    def endpoint(self) -> str | None:
        """URL de l'API telle qu'un autre poste la joint. None sans serveur."""
        if self.listen_host is None or self.listen_port is None:
            return None
        if is_loopback(self.listen_host):
            return f"http://{LOCAL_HOST}:{self.listen_port}/v1"
        return f"http://{local_ip()}:{self.listen_port}/v1"

    # --- decouverte Bonjour (mode replica) ----------------------------------------------------

    def _advertised_txt(self) -> dict:
        """TXT annonce : le modele charge (vide sinon), le role, la version et l'empreinte de grappe."""
        with self._lock:
            model = self.model_id if self.loaded() else None
        return {
            "role": self.config.role,
            "version": VERSION,
            "model": model or "",
            "cluster": discovery.cluster_tag(self.config.cluster_secret),
        }

    def start_discovery(self) -> None:
        """Annonce ce Mac et cherche les pairs. Ne fait rien hors mode `replica` ou sans serveur ecoutant."""
        if self.config.mode != "replica" or self.listen_port is None:
            return
        with self._lock:
            if self.advertiser is not None:
                return
            port = self.listen_port
            advertiser = discovery.Advertiser(self._node_name, port, self._advertised_txt(), self._dns_sd)
            self.advertiser = advertiser
            self.browser = discovery.Browser(own_name=self._node_name, dns_sd=self._dns_sd)
            browser = self.browser
        advertiser.start()
        browser.start()
        self._sync_polling()

    def _stop_discovery(self) -> None:
        self.replicas.stop()
        with self._lock:
            advertiser, browser = self.advertiser, self.browser
            self.advertiser, self.browser = None, None
        if advertiser is not None:
            advertiser.stop()
        if browser is not None:
            browser.stop()

    def _sync_polling(self) -> None:
        """Sondage des replicas : mode replica, role master, decouverte lancee. Sinon arret et vidage."""
        wanted = self.browser is not None and self.config.mode == "replica" and self.config.role == "master"
        if wanted:
            self.replicas.start()
        else:
            self.replicas.stop()
            self.replicas.clear()

    def set_role(self, role: str) -> None:
        """Change le role, sauve, republie le TXT Bonjour, demarre ou arrete le sondage.

        Leve ValueError (role inconnu) ou Busy : le role ne change pas tant qu'un modele de chat est charge ou
        en chargement. Quitter le role master arrete la flotte et oublie le modele pousse ; y revenir ne le
        repousse pas, la grappe resterait sur le master seul. Le meme role : sans effet. Le modele
        d'embeddings ne compte pas : il est local.
        """
        if role not in ROLES:
            raise ValueError(f"role invalide : {role!r} (attendu : {', '.join(ROLES)})")
        with self._lock:
            if role == self.config.role:
                return
            if self._loading or self.runner is not None:
                raise Busy(
                    "un modèle est chargé ou en cours de chargement : le décharger avant de changer de rôle"
                )
        if role == "replica":
            # Un replica ne pousse plus rien : la flotte s'arrete et oublie le modele voulu.
            self.fleet.stop()
        with self._lock:
            self.config.role = role
            self._save_config()
        self._refresh_advertisement()
        self._sync_polling()

    def set_mode(self, mode: str) -> None:
        """Change le mode, sauve, et applique ce qui en depend. Leve ValueError (mode inconnu) ou Busy.

        Refuse tant qu'un modele est charge ou en chargement : le mode decide quels modeles sont admis.
        Entree en `replica` : la decouverte demarre (si le serveur ecoute). Sortie de `replica` : decouverte,
        sondage et flotte s'arretent.
        """
        if mode not in MODES:
            raise ValueError(f"mode invalide : {mode!r} (attendu : {', '.join(MODES)})")
        with self._lock:
            if self._loading or self.runner is not None:
                raise Busy("un modèle est chargé ou en cours de chargement : le décharger d'abord")
            previous = self.config.mode
            self.config.mode = mode
            self._save_config()
        if mode == "replica":
            self.start_discovery()
        elif previous == "replica":
            self.fleet.stop()
            self._stop_discovery()

    def _refresh_advertisement(self) -> None:
        """Republie le TXT si l'annonce tourne : il suit le modele charge."""
        advertiser = self.advertiser
        if advertiser is not None:
            advertiser.update(self._advertised_txt())

    def peers(self) -> list[dict]:
        """Pairs resolus du reseau local. Vide si la decouverte ne tourne pas."""
        browser = self.browser
        return browser.peers() if browser is not None else []

    # --- cycle de vie du modele -------------------------------------------------------------

    def ram_bytes(self) -> int:
        return self._ram_bytes()

    def local_models(self) -> list[dict]:
        return models.scan(self.config.models_dir, trusted=self.code_trusted)

    # --- configuration persistee --------------------------------------------------------------

    def _save_config(self) -> None:
        """Ecrit la configuration si `config_path` est defini. Erreur d'ecriture : journal, rien de leve."""
        if self.config_path is None:
            return
        try:
            write_config(self.config, self.config_path)
        except OSError as err:
            self.activity.add("error", {"message": f"ecriture de la configuration impossible : {err}"})

    # --- registre de confiance du code ------------------------------------------------------------

    def _trusted_path(self) -> Path | None:
        return self.config_path.parent / TRUSTED_CODE_NAME if self.config_path is not None else None

    def _read_trusted(self) -> dict[str, str]:
        """Registre du disque. Absent, illisible ou mal forme : registre vide, sans exception."""
        target = self._trusted_path()
        if target is None:
            return {}
        try:
            data = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        if not isinstance(data, dict):
            return {}
        if not all(isinstance(key, str) and isinstance(value, str) for key, value in data.items()):
            return {}
        return dict(data)

    def _write_trusted(self) -> None:
        """Ecrit le registre trie, atomiquement, en 0600. Erreur d'ecriture : journal, rien de leve.

        A appeler sous `_lock`.
        """
        target = self._trusted_path()
        if target is None:
            return
        tmp = target.with_name(target.name + ".tmp")
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as out:
                out.write(json.dumps(self._trusted, ensure_ascii=False, indent=2, sort_keys=True))
            os.chmod(tmp, 0o600)
            os.replace(tmp, target)
        except OSError as err:
            self.activity.add("error", {"message": f"ecriture du registre de confiance impossible : {err}"})

    def code_trusted(self, path: Path) -> bool:
        """Vrai si le registre porte ce modele avec l'empreinte de son code telle qu'elle est maintenant."""
        resolved = Path(path).resolve()
        with self._lock:
            recorded = self._trusted.get(str(resolved))
        if recorded is None:
            return False
        try:
            return recorded == models.code_digest(resolved)
        except OSError:
            return False

    def trust_code(self, path: Path) -> None:
        """Inscrit au registre l'empreinte courante du code du modele, et sauve. Leve OSError si illisible."""
        self._remember_code(Path(path), models.code_digest(Path(path)))

    def _remember_code(self, path: Path, digest: str) -> None:
        with self._lock:
            self._trusted[str(path.resolve())] = digest
            self._write_trusted()

    def _trust_installed(self, path: Path, entry: dict) -> None:
        """Callback des telechargements : le modele fraichement installe est inscrit au registre."""
        self.trust_code(path)

    def public_config(self) -> dict:
        """La configuration telle qu'exposee en HTTP : sans les secrets."""
        data = asdict(self.config)
        for key in SECRET_KEYS:
            data.pop(key, None)
        data["models_dir"] = str(self.config.models_dir)
        data["api_key_set"] = bool(self.config.api_key)
        data["published"] = self.config.host == PUBLISHED_HOST
        return data

    # --- appairage et secret de grappe ----------------------------------------------------------

    def set_cluster_secret(self, secret: str | None) -> None:
        """Pose (ou efface, avec None) le secret de grappe, sauve, et republie le TXT Bonjour."""
        with self._lock:
            self.config.cluster_secret = secret
            self._save_config()
        self._refresh_advertisement()

    def _prune_join_sessions(self, now: float) -> None:
        """Retire les sessions expirees. A appeler sous `_lock`."""
        for session_id in [k for k, s in self.join_sessions.items() if s.expires_at <= now]:
            del self.join_sessions[session_id]

    def start_join(self, client_public: int) -> tuple[str, int]:
        """Cote master, `join/start` : ouvre une session. Rend (identifiant, cle publique du serveur).

        Leve `PairingClosed` s'il n'y a aucun code actif.
        """
        with self._lock:
            if self.pairing.active_code() is None:
                raise PairingClosed("aucun code d'appairage actif")
            now = time.time()
            self._prune_join_sessions(now)
            if len(self.join_sessions) >= JOIN_SESSIONS_MAX:
                oldest = min(self.join_sessions, key=lambda k: self.join_sessions[k].expires_at)
                del self.join_sessions[oldest]
            private, public = dh_keypair()
            session_id = secrets.token_hex(16)
            self.join_sessions[session_id] = JoinSession(
                private, public, client_public, now + JOIN_SESSION_TTL_S
            )
            return session_id, public

    def finish_join(self, session_id: str, client_proof: str) -> dict:
        """Cote master, `join/finish` : verifie la preuve du replica, puis rend la preuve et le secret scelle.

        Une session ne sert qu'une fois. Preuve fausse : echec du code, session detruite (`BadCode`).
        Leve `BadSession` (inconnue ou expiree) ou `PairingClosed` (plus de code actif).
        """
        with self._lock:
            self._prune_join_sessions(time.time())
            session = self.join_sessions.pop(session_id, None)
            if session is None:
                raise BadSession("session d'appairage inconnue ou expirée")
            code = self.pairing.active_code()
            if code is None:
                raise PairingClosed("aucun code d'appairage actif")
            shared = dh_shared(session.private, session.public_client)
            key = session_key(shared, code, session.public_client, session.public_server)
            if not hmac.compare_digest(client_proof.encode("utf-8"), proof(key, "client").encode("ascii")):
                self.pairing.record_failure()
                raise BadCode("code d'appairage incorrect")
            if not self.config.cluster_secret:
                self.set_cluster_secret(new_secret())
            self.pairing.consume()
            return {"proof": proof(key, "server"), "sealed": seal(key, self.config.cluster_secret)}

    def join_cluster(self, master: str, code: str, timeout_s: float = 10) -> None:
        """Cote replica : s'appaire au master `hote:port` avec le code affiche, puis pose le secret.

        Le code et le secret ne sont jamais envoyes en clair. Leve ValueError (forme de `master`) ou
        `JoinFailed` (reseau, refus, preuve du master invalide).
        """
        host, port = _split_master(master)
        base = f"http://{host}:{port}"
        private, public = dh_keypair()
        started = _post_json(
            base + "/cluster/join/start", {"name": self._node_name, "public": hex(public)}, timeout_s
        )
        try:
            session_id = started["session"]
            server_public = parse_public(started["public"])
            if not isinstance(session_id, str):
                raise ValueError("session : chaîne attendue")
            shared = dh_shared(private, server_public)
        except (KeyError, TypeError, ValueError) as err:
            raise JoinFailed(f"réponse du master invalide : {err}") from None
        key = session_key(shared, code, public, server_public)
        finished = _post_json(
            base + "/cluster/join/finish",
            {"session": session_id, "proof": proof(key, "client")},
            timeout_s,
        )
        server_proof = finished.get("proof")
        if not isinstance(server_proof, str) or not hmac.compare_digest(
            server_proof.encode("utf-8"), proof(key, "server").encode("ascii")
        ):
            raise JoinFailed("preuve du master invalide : code d'appairage incorrect ou master usurpé")
        try:
            secret = unseal(key, finished.get("sealed"))
        except (TypeError, ValueError) as err:
            raise JoinFailed(f"secret scellé invalide : {err}") from None
        self.set_cluster_secret(secret)

    def set_autoload(self, value: bool) -> None:
        with self._lock:
            self.config.autoload = value
            self._save_config()

    def update_config(
        self,
        autoload: Any = _UNSET,
        publish: Any = _UNSET,
        api_key: Any = _UNSET,
        models_dir: Any = _UNSET,
        batch: Any = _UNSET,
    ) -> None:
        """Applique les reglages donnes (absents = inchanges) et sauve une seule fois.

        Tout est valide avant la moindre modification : une valeur refusee ne change rien.
        `api_key` None efface la cle ; une chaine est retiree de ses espaces de bord et stockee ainsi.
        La cle est facultative, meme pour publier. `models_dir` : chemin du dossier des modeles, effet
        immediat, sans redemarrage. `batch` : lot continu ; il ne change qu'a vide (leve `Busy` si un
        modele est charge ou en chargement et que la valeur change). Leve ValueError (message pour le
        client) si la demande est invalide.
        """
        if all(value is _UNSET for value in (autoload, publish, api_key, models_dir, batch)):
            raise ValueError("au moins une clé requise : autoload, publish, api_key, models_dir ou batch")
        if autoload is not _UNSET and not isinstance(autoload, bool):
            raise ValueError("autoload : un booléen attendu")
        if publish is not _UNSET and not isinstance(publish, bool):
            raise ValueError("publish : un booléen attendu")
        if batch is not _UNSET and not isinstance(batch, bool):
            raise ValueError("batch : un booléen attendu")
        if api_key is not _UNSET and api_key is not None:
            if not isinstance(api_key, str):
                raise ValueError("api_key : une chaîne non vide, ou null")
            api_key = api_key.strip()
            if not api_key:
                raise ValueError("api_key : une chaîne non vide, ou null")
        folder = None if models_dir is _UNSET else _models_dir_path(models_dir)
        with self._lock:
            changes_batch = batch is not _UNSET and batch != self.config.batch
            if changes_batch and (self._loading or self.runner is not None):
                raise Busy(
                    "un modèle est chargé ou en cours de chargement : "
                    "le décharger avant de changer ce réglage"
                )
            host = self.config.host
            if publish is not _UNSET:
                host = PUBLISHED_HOST if publish else LOCAL_HOST
            key = self.config.api_key if api_key is _UNSET else api_key
            if folder is not None:
                if self.downloads.busy:
                    raise ValueError("models_dir : un transfert de modèle est en cours, réessayer après")
                _create_models_dir(folder)
                try:
                    self.downloads.set_models_dir(folder)
                except DownloadBusy as err:
                    raise ValueError(f"models_dir : {err}") from None
                self.config.models_dir = folder
            if autoload is not _UNSET:
                self.config.autoload = autoload
            if batch is not _UNSET:
                self.config.batch = batch
            self.config.host = host
            self.config.api_key = key
            self._save_config()

    def startup(self) -> None:
        """Recharge le modele de la configuration si l'autoload est actif. Ne leve jamais.

        Modele disparu ou trop gros : l'erreur est gardee dans `self.error`, `config.model` est conserve.
        Le dossier des modeles est cree s'il manque : l'utilisateur doit pouvoir l'ouvrir des le premier
        lancement. Un echec de creation n'empeche pas le serveur de demarrer.
        """
        try:
            self.config.models_dir.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            self.activity.add("error", {"message": f"dossier des modèles : création impossible ({err})"})
        if self.config.autoload and self.config.model is not None:
            try:
                self.load(self.config.model)
            except (ValueError, TooLarge, UntrustedCode, LoadRefused) as err:
                with self._lock:
                    self.error = str(err)
                self.activity.add("error", {"message": str(err)})
        if self.config.autoload and self.config.embeddings_model is not None:
            try:
                self.load(self.config.embeddings_model)
            except (ValueError, TooLarge, UntrustedCode, LoadRefused) as err:
                with self._lock:
                    self.embeddings_error = str(err)
                self.activity.add("error", {"message": str(err), "kind": "embeddings"})

    def _decision_target(self, path: Path) -> tuple[str, int] | None:
        """Classe le dossier selon le mode. Rend (interpreteur, port) pour un modele de decision, None pour
        un runner de generation. Leve `LoadRefused` si le mode et le dossier ne vont pas ensemble.
        """
        probe = self._decision_probe(str(path))
        backend, install = probe.get("backend"), probe.get("install")
        if self.config.mode == "decision":
            if probe.get("ok") is not True:
                raise NotADecisionModel(
                    str(probe.get("error") or "dossier non reconnu comme modèle de décision")
                )
            if install in TORCH_INSTALLS:
                raise FormatNeedsTorch(
                    f"backend {backend} : format {install}, qui exige PyTorch (non embarqué)"
                )
            python = self.decision_pythons.get(install)
            if python is None:
                hint = f" (variable {PYTHON_MLXVLM_ENV})" if install == "mlxvlm" else ""
                raise DecisionBackendMissing(
                    f"backend {backend} : paquets {install} requis, aucun interpréteur configuré{hint}"
                )
            return python, self.config.port + DECISION_PORT_OFFSET
        if probe.get("ok") is True:
            raise DecisionModelNeedsDecisionMode(
                f"modèle de décision (backend {backend}) : passer en mode decision avant de le charger"
            )
        return None

    def _loader_ignores_model_code(self, path: Path, decision_target: tuple[str, int] | None) -> bool:
        """Vrai si ce chargement ne peut executer aucun fichier du dossier du modele (voir
        `decision.NO_MODEL_CODE_BACKENDS`) : la confirmation de code n'a alors pas d'objet."""
        if decision_target is None:
            return False
        return self._decision_probe(str(path)).get("backend") in NO_MODEL_CODE_BACKENDS

    def _embed_occupied(self) -> bool:
        """Vrai si un modele d'embeddings est charge ou en chargement (sa RAM compte). Appele sous `_lock`."""
        if self._embed_loading:
            return True
        return self.embedder is not None and self.embedder.state in ("loading",) + LOADED_STATES

    def _load_embeddings(self, path: Path, ref: str, force: bool, allow_code: bool) -> str:
        """Lance le chargement d'un modele d'embeddings en arriere-plan, sans toucher au chat. Rend son id."""
        with self._lock:
            if self._embed_loading:
                raise Busy("un chargement d'embeddings est déjà en cours")
        refusal = models.embeddings_refusal(path)
        if refusal is not None:
            raise EmbeddingsModelIncomplete(refusal)
        python = self.decision_pythons.get("mlxvlm")
        if python is None:
            raise EmbeddingsBackendMissing(
                "modèle d'embeddings : il exige mlx-vlm, et l'interpréteur qui le porte n'est pas configuré "
                f"(variable {PYTHON_MLXVLM_ENV})"
            )
        if models.has_custom_code(path) and not self.code_trusted(path) and not allow_code:
            raise UntrustedCode(models.code_files(path))
        local_ids = {item["id"] for item in models.scan(self.config.models_dir)}
        model_id = ref if ref in local_ids else path.name
        if not force:
            with self._lock:
                other = self.model_path if (self.loaded() or self._loading) else None
            size = models.folder_size(path) + (models.folder_size(Path(other)) if other else 0)
            ram = self.ram_bytes()
            if not models.fits(size, ram):
                raise TooLarge(size, ram)
        with self._lock:
            if self._embed_loading:
                raise Busy("un chargement d'embeddings est déjà en cours")
            self._embed_loading = True
            self.activity.add("load", {"model": model_id, "kind": "embeddings"})
            self._embed_thread = threading.Thread(
                target=self._embed_worker,
                args=(str(path), model_id, ref, allow_code, python),
                daemon=True,
            )
            self._embed_thread.start()
        return model_id

    def _embed_worker(self, path: str, model_id: str, ref: str, allow_code: bool, python: str) -> None:
        try:
            digest: str | None = None
            if allow_code:
                try:
                    digest = models.code_digest(Path(path))
                except OSError as err:
                    with self._lock:
                        self.embeddings_error = f"empreinte du code impossible : {err}"
                    self.activity.add("error", {"message": self.embeddings_error, "kind": "embeddings"})
                    return
            with self._lock:
                old, old_id = self.embedder, self.embeddings_id
                self.embedder, self.embeddings_id, self.embeddings_path = None, None, None
                self.embeddings_error = None
            if old is not None:
                old.stop()
                self.activity.add("unload", {"model": old_id, "kind": "embeddings"})
            embedder = self._embed_runner_factory(python, path)
            embedder.on_done = self.tokens.count_done
            # Affecte avant `start` : pendant le chargement, l'etat montre le processus `loading`.
            with self._lock:
                self.embedder, self.embeddings_id, self.embeddings_path = embedder, model_id, path
            try:
                embedder.start(self.load_timeout_s)
            except RunnerError as err:
                with self._lock:
                    self.embeddings_error = str(err)
                self.activity.add("error", {"message": str(err), "kind": "embeddings"})
                return
            self.activity.add("loaded", {"model": model_id, "kind": "embeddings"})
            with self._lock:
                self.config.embeddings_model = ref
                self._save_config()
                if digest is not None:
                    self._remember_code(Path(path), digest)
        finally:
            with self._lock:
                self._embed_loading = False

    def _unload_embeddings(self) -> None:
        with self._lock:
            if self._embed_loading:
                raise Busy("un chargement d'embeddings est en cours")
            embedder, model_id = self.embedder, self.embeddings_id
            if embedder is not None:
                embedder.stop()
                self.activity.add("unload", {"model": model_id, "kind": "embeddings"})
            self.embedder, self.embeddings_id, self.embeddings_path = None, None, None
            self.embeddings_error = None
            self.config.embeddings_model = None
            self._save_config()

    def _external_target(self, path: Path) -> neutrino.NeutrinoTarget | splash.SplashTarget | None:
        """Moteur externe qui sert `path` : Neutrino-2 d'abord, puis Splash. None : runner Odyssai-one.

        Leve `NeutrinoEngineMissing` ou `SplashRecipeRefused` (refus du chargement).
        """
        try:
            target = self._neutrino_resolver(path)
        except neutrino.EngineMissing as err:
            raise NeutrinoEngineMissing(str(err)) from None
        if target is not None:
            return target
        try:
            return self._splash_resolver(path, self.config.models_dir)
        except splash.RecipeError as err:
            raise SplashRecipeRefused(str(err)) from None

    def load(self, ref: str, force: bool = False, allow_code: bool = False, batch: bool | None = None) -> str:
        """Lance le chargement en arriere-plan et rend tout de suite l'id du modele.

        `ref` : id de la liste locale, ou chemin d'un dossier de modele. La sonde classe le dossier selon le
        mode (`LoadRefused` si ce n'est pas le bon mode ou format). Refuse (`TooLarge`) un modele
        qui ne tient pas dans la RAM, sauf avec `force`. Refuse (`UntrustedCode`) un modele dont le code
        n'est pas au registre de confiance (empreinte courante), sauf avec `allow_code`. Tous ces controles
        precedent tout changement d'etat. `batch` : mode lot pour ce chargement ; None prend le reglage
        `config.batch`. Le lot ne concerne qu'un modele de conversation : embeddings et decision chargent
        comme avant.
        """
        path = models.resolve(self.config.models_dir, ref)
        if path is None:
            raise ValueError(f"dossier de modele introuvable : {ref}")
        if models.is_embeddings(path):
            return self._load_embeddings(path, ref, force, allow_code)
        with self._lock:
            if self._loading:
                raise Busy("un chargement est deja en cours")
        decision_target = self._decision_target(path)
        external = self._external_target(path) if decision_target is None else None
        # Generation par un runner Odyssai-one (ni decision, ni moteur externe).
        internal = decision_target is None and external is None
        splash_only = (path / splash.RECIPE_FILE).is_file() and not (path / "config.json").is_file()
        if internal and splash_only:
            raise SplashRecipeRefused(
                f"ce modèle n'a pas de poids locaux ({splash.RECIPE_FILE}) : "
                "il exige Splash, introuvable sur ce Mac"
            )
        if external is None:
            refusal = models.compressed_tensors_refusal(path)
            if refusal is not None:
                raise CompressedTensorsRefused(refusal)
        batch_mode = (self.config.batch if batch is None else batch) and internal
        # Le lot passe par le runner mlx-lm. Un modele que mlx-lm ne sait pas construire (Qwen4, ...) charge
        # sans lot, sur son runner habituel, au lieu de faire mourir le runner au demarrage.
        batch_ignored = batch_mode and not models.mlx_lm_knows(path)
        if batch_ignored:
            batch_mode = False
        # Modele de generation avec drafter ou vision : (interpreteur mlx-vlm, dossier du drafter ou None),
        # resolu une fois ici. Un modele vision tourne sur mlx-vlm meme sans drafter. En lot, le modele passe
        # par le runner mlx-lm : drafter et vision sont ignores. Avec Splash, Splash porte vision et DFlash2.
        drafter: tuple[str, str | None] | None = None
        draft_dir = models.drafter_dir(path) if internal and not batch_mode else None
        vision = internal and not batch_mode and models.is_vision(path)
        if draft_dir is not None or vision:
            python_mlxvlm = self.decision_pythons.get("mlxvlm")
            if python_mlxvlm is None:
                if draft_dir is not None:
                    message = (
                        "ce modèle a un drafter (drafter/config.json) : il exige mlx-vlm, et l'interpréteur "
                        f"qui le porte n'est pas configuré (variable {PYTHON_MLXVLM_ENV})"
                    )
                else:
                    message = (
                        "ce modèle lit les images : il exige mlx-vlm, et l'interpréteur "
                        f"qui le porte n'est pas configuré (variable {PYTHON_MLXVLM_ENV})"
                    )
                raise DrafterBackendMissing(message)
            drafter = (python_mlxvlm, str(draft_dir) if draft_dir is not None else None)
        if not self._loader_ignores_model_code(path, decision_target):
            if models.has_custom_code(path) and not self.code_trusted(path) and not allow_code:
                raise UntrustedCode(models.code_files(path))
        local_ids = {item["id"] for item in models.scan(self.config.models_dir)}
        model_id = ref if ref in local_ids else path.name
        if not force:
            size, ram = models.folder_size(path), self.ram_bytes()
            with self._lock:
                other = self.embeddings_path if self._embed_occupied() else None
            if other is not None:
                size += models.folder_size(Path(other))
            if not models.fits(size, ram):
                raise TooLarge(size, ram)
        with self._lock:
            if self._loading:
                raise Busy("un chargement est deja en cours")
            self._loading = True
            detail = {"model": model_id}
            if batch_ignored:
                detail["batch"] = "ignoré : mlx-lm ne connaît pas ce type de modèle"
            if isinstance(external, neutrino.NeutrinoTarget):
                detail["backend"] = "neutrino"
            elif isinstance(external, splash.SplashTarget):
                detail["backend"] = f"splash ({external.family or external.recipe.hub_model})"
            self.activity.add("load", detail)
            self._thread = threading.Thread(
                target=self._load_worker,
                args=(
                    str(path),
                    model_id,
                    ref,
                    allow_code,
                    decision_target,
                    drafter,
                    batch_mode,
                    external,
                ),
                daemon=True,
            )
            self._thread.start()
        return model_id

    def _load_worker(
        self,
        path: str,
        model_id: str,
        ref: str,
        allow_code: bool,
        decision_target: tuple[str, int] | None,
        drafter: tuple[str, str | None] | None = None,
        batch: bool = False,
        external: splash.SplashTarget | neutrino.NeutrinoTarget | None = None,
    ) -> None:
        loaded = False
        try:
            # Avec `allow_code`, l'empreinte est prise avant le runner : elle couvre le code approuve.
            digest: str | None = None
            if allow_code:
                try:
                    digest = models.code_digest(Path(path))
                except OSError as err:
                    with self._lock:
                        self.error = f"empreinte du code impossible : {err}"
                    self.activity.add("error", {"message": self.error})
                    return
            with self._lock:
                old, old_id = self.runner, self.model_id
                self.runner, self.model_id, self.model_path, self.error = None, None, None, None
                self.vision = False
            if old is not None:
                try:
                    old.stop()
                except (RunnerError, DecisionError) as err:
                    # Ancien runner bloque dans le noyau : pas de chargement sur un GPU qui ne repond plus.
                    with self._lock:
                        self.error = str(err)
                    self.activity.add("error", {"message": str(err)})
                    return
                self.activity.add("unload", {"model": old_id})
            if decision_target is None:
                if isinstance(external, neutrino.NeutrinoTarget):
                    runner = self._neutrino_runner_factory(path, model_id, external)
                elif isinstance(external, splash.SplashTarget):
                    runner = self._splash_runner_factory(path, model_id, external)
                elif batch:
                    runner = self._batch_runner_factory(path)
                elif drafter is None:
                    runner = self.runner_factory(path)
                else:
                    runner = self._drafter_runner_factory(drafter[0], path, drafter[1])
            else:
                python, port = decision_target
                runner = self._decision_factory(python, path, port, model_id)
            if isinstance(runner, Runner):
                runner.on_done = self.tokens.count_done
            # Affecte avant `start` : pendant le chargement, /admin/state montre le runner `loading`.
            # Vision : runner Splash (sauf Flint) ou runner mlx-vlm sur un modele qui lit les images.
            vision = (
                decision_target is None
                and models.is_vision(path)
                and (
                    (isinstance(external, splash.SplashTarget) and external.family != "Flint")
                    or (not batch and drafter is not None)
                )
            )
            with self._lock:
                self.runner = runner
                self.model_id = model_id
                self.model_path = path
                self.vision = vision
            try:
                runner.start(self.load_timeout_s)
            except (RunnerError, DecisionError) as err:
                with self._lock:
                    self.error = str(err)
                self.activity.add("error", {"message": str(err)})
                return
            self.activity.add("loaded", {"model": model_id})
            self.tokens.reset_load()
            # Seul un chargement reussi change la configuration : la reference telle que recue.
            with self._lock:
                self.config.model = ref
                self._save_config()
                # Chargement reussi avec `allow_code` : le code tel qu'approuve est inscrit au registre.
                if digest is not None:
                    self._remember_code(Path(path), digest)
            loaded = True
        finally:
            with self._lock:
                self._loading = False
            self._refresh_advertisement()
        # Hors du chargement : le manifeste peut hacher de gros fichiers, sans bloquer un load ni un unload.
        # Un modele de decision ne part jamais vers les replicas.
        if loaded and self.config.role == "master" and decision_target is None:
            self._propagate(Path(path), batch)

    def _shareable_id(self, path: Path) -> str | None:
        """Id du modele de `models_dir` installe a `path`, ou None : le master ne sert que ceux-la."""
        target = path.resolve()
        for item in models.scan(self.config.models_dir):
            if Path(item["path"]).resolve() == target:
                return item["id"]
        return None

    def _propagate(self, path: Path, batch: bool = False) -> None:
        """Master : pousse le modele charge vers les replicas, avec son mode lot effectif. Erreur d'E/S :
        journal, replicas refuses."""
        try:
            shareable = self._shareable_id(path)
            if shareable is None:
                self.fleet.refuse("model_not_shareable")
                return
            total = sync_master.manifest(shareable, path)["total_bytes"]
            with self._lock:
                still_loaded = self.loaded() and self.model_id == shareable
            if still_loaded:
                self.fleet.propagate(shareable, total, batch=batch)
        except OSError as err:
            self.activity.add("error", {"message": f"propagation vers les replicas impossible : {err}"})
            self.fleet.refuse("manifest_unreadable")

    def wait_loaded(self, timeout: float) -> bool:
        """Attend la fin du chargement en cours, au plus `timeout` s. Vrai si plus rien ne charge."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.loading

    def unload(self, kind: str | None = None) -> None:
        """`None` ou `chat` : modele de generation. `embeddings` : modele d'embeddings. Autre : erreur."""
        if kind not in (None, "chat", "embeddings"):
            raise ValueError(f"kind invalide : {kind!r} (attendu : chat ou embeddings)")
        if kind == "embeddings":
            self._unload_embeddings()
            return
        with self._lock:
            if self._loading:
                raise Busy("un chargement est en cours")
            runner, model_id = self.runner, self.model_id
            if runner is not None:
                try:
                    runner.stop()
                except (RunnerError, DecisionError) as err:
                    self.error = str(err)
                    self.activity.add("error", {"message": str(err)})
                self.runner = None
                self.model_id = None
                self.model_path = None
                self.vision = False
                self.config.model = None
                self._save_config()
                self.activity.add("unload", {"model": model_id})
        if runner is not None:
            self._refresh_advertisement()
        # Master : les replicas se dechargent aussi. Leur echec ne fait pas echouer celui du master.
        if self.config.role == "master":
            self.fleet.unload_all()

    def cancel(self, request_id: str | None = None) -> None:
        with self._lock:
            if self.kind == "chat":  # un serveur de decision n'a pas de generation à annuler
                self.runner.cancel(request_id)
            self.activity.add("cancel", {"id": request_id})

    def stop(self) -> None:
        """Refuse les nouvelles inferences ; le modele reste charge."""
        with self._lock:
            self.accepting = False
            self.activity.add("stop")

    def start(self) -> None:
        with self._lock:
            self.accepting = True
            self.activity.add("start")

    def shutdown(self) -> None:
        """Annule un telechargement en cours, puis attend un chargement (chacun au plus 5 s).

        Appele a l'arret du serveur, avant d'arreter le runner.
        """
        self._stop_discovery()
        self.fleet.stop()
        self.downloads.shutdown(5)
        self.wait_loaded(5)
        with self._lock:
            runner = self.runner
        if runner is not None:
            runner.stop()
        thread = self._embed_thread
        if thread is not None:
            thread.join(5)
        with self._lock:
            embedder = self.embedder
        if embedder is not None:
            embedder.stop()

    # --- inference ----------------------------------------------------------------------------

    def generate(self, req: dict) -> Iterator[dict]:
        """Point d'entree unique de l'inference. Leve `Stopped` ou `RunnerError` avant tout flux.

        Rend les evenements du runner ; au terminal, journalise `done` ou `error`.
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("serveur arrete")
            if self.config.mode == "decision":
                raise DecisionModelLoaded(
                    "mode decision : le modèle de décision se sert par /v1/systemone ou /v1/evaluate, "
                    "pas par la génération"
                )
            if not self.loaded():
                raise RunnerError("aucun modele charge")
            events = self.runner.generate(req)
            self.activity.add("request", {"id": req["id"]})
        return self._relay(events, req["id"])

    def embed(self, inputs: list[str]) -> dict:
        """Vecteurs de `inputs` par le processus d'embeddings. Rend l'evenement `done` (+ `model`).

        Leve `Stopped`, `EmbeddingsNotLoaded` (rien de pret, avant envoi), ou `RunnerError` (erreur
        du processus).
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("serveur arrete")
            embedder, model_id = self.embedder, self.embeddings_id
            if embedder is None or embedder.state not in LOADED_STATES:
                raise EmbeddingsNotLoaded("aucun modèle d'embeddings chargé")
            request_id = "emb-" + uuid.uuid4().hex
            events = embedder.generate({"id": request_id, "input": inputs})
            self.activity.add("request", {"id": request_id, "kind": "embeddings", "inputs": len(inputs)})
        for event in events:
            kind = event.get("event")
            if kind == "done":
                self.activity.add("done", {"id": request_id, "kind": "embeddings", "inputs": len(inputs)})
                return {**event, "model": model_id}
            if kind == "error":
                message = str(event.get("error", "erreur du runner"))
                self.activity.add("error", {"id": request_id, "kind": "embeddings", "message": message})
                raise RunnerError(message)
        raise RunnerError("le processus d'embeddings n'a pas répondu")

    def decide(self, path: str, raw_body: bytes, content_type: str | None) -> tuple[int, str, bytes]:
        """Relaie une requete de decision vers le serveur de decision. Rend (statut, Content-Type, corps).

        Leve `Stopped` (serveur arrete), `NotInDecisionMode`, `RunnerError` (pas de modele de decision
        pret), ou relance `DecisionError` (serveur injoignable) apres l'avoir journalisee.
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("serveur arrete")
            if self.config.mode != "decision":
                raise NotInDecisionMode("les routes de décision ne servent qu'en mode decision")
            runner = self.runner
            if self.kind != "decision" or runner.state != "ready":
                raise RunnerError("aucun modèle de décision prêt")
            request_id = "dec-" + uuid.uuid4().hex
            self._decide_pending += 1
            self.activity.add("request", {"id": request_id, "path": path})
        try:
            status, ctype, body = runner.forward(path, raw_body, content_type)
        except DecisionError as err:
            self.activity.add("error", {"id": request_id, "message": str(err)})
            raise
        finally:
            with self._lock:
                self._decide_pending -= 1
        self.activity.add("done", {"id": request_id, "path": path, "status": status})
        if 200 <= status < 300:
            try:
                self.tokens.count_usage(json.loads(body).get("usage"))
            except (ValueError, AttributeError):
                pass  # reponse sans JSON objet : rien a compter
        return status, ctype, body

    def _relay(self, events: Iterator[dict], request_id: str) -> Iterator[dict]:
        for event in events:
            kind = event.get("event")
            # Journal avant de rendre le terminal : il est ecrit meme si le consommateur s'arrete la.
            if kind == "done":
                self.activity.add(
                    "done",
                    {
                        "id": request_id,
                        "finish_reason": event.get("finish_reason"),
                        "tokens": event.get("ntoks"),
                        "tps": event.get("tps"),
                    },
                )
            elif kind == "error":
                self.activity.add(
                    "error", {"id": request_id, "message": str(event.get("error", "erreur du runner"))}
                )
            yield event
