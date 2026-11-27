"""Etat partage du serveur : runner courant, modele charge, derniere erreur, journal. Aucun code HTTP ici."""

from __future__ import annotations

import ipaddress
import socket
import sys
import threading
from collections.abc import Callable, Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from one import VERSION, models
from one.activity import Activity
from one.catalog import Catalog
from one.config import Config
from one.config import save as write_config
from one.download import Downloads, UnknownModel
from one.supervisor import Runner, RunnerError, runner_command

# Cles de la configuration jamais exposees par `public_config`.
SECRET_KEYS = ("api_key", "cluster_secret")

# Fichier du cache du catalogue, dans le dossier `cache_dir` de l'Engine.
CATALOG_CACHE_NAME = "catalog.json"
GIB = 1024**3

LOADED_STATES = ("ready", "busy")

# Adresses d'ecoute : publier = toutes les interfaces ; sinon boucle locale seule.
PUBLISHED_HOST = "0.0.0.0"
LOCAL_HOST = "127.0.0.1"
API_KEY_MIN_LENGTH = 16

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


def _default_runner_factory(path: str) -> Runner:
    return Runner(*runner_command(sys.executable, path))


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
        cache_dir: Path | None = None,
    ):
        self.config = config
        # Fichier ou la configuration est ecrite. None : rien n'est ecrit sur disque.
        self.config_path = config_path
        # Catalogue des modeles. `cache_dir` None : aucun cache disque.
        cache_file = cache_dir / CATALOG_CACHE_NAME if cache_dir is not None else None
        self.catalog = Catalog(config.catalog_url, cache_file)
        # Telechargements des modeles du catalogue, dans le dossier des modeles.
        self.downloads = Downloads(config.models_dir)
        # Adresse reelle du serveur, posee par `make_server`. None tant qu'aucun serveur n'existe.
        self.listen_host: str | None = None
        self.listen_port: int | None = None
        self.runner = runner
        self.model_id = model_id
        # Dossier absolu du modele charge : son nom porte le nom du modele, meme quand l'id est une empreinte.
        self.model_path = model_path
        self.error: str | None = None
        self.runner_factory = runner_factory or _default_runner_factory
        self.load_timeout_s = load_timeout_s
        self._ram_bytes = ram_bytes or models.ram_bytes
        self.activity = Activity()
        self.accepting = True
        self._lock = threading.RLock()
        self._loading = False
        self._thread: threading.Thread | None = None

    @property
    def loading(self) -> bool:
        with self._lock:
            return self._loading

    def loaded(self) -> bool:
        return self.runner is not None and self.model_id is not None and self.runner.state in LOADED_STATES

    def think_model(self) -> str | None:
        """Nom servant a choisir les balises think : le chemin du modele, sinon son id."""
        return self.model_path or self.model_id

    def models(self) -> list[dict]:
        if not self.loaded():
            return []
        return [{"id": self.model_id, "object": "model", "owned_by": "odyssai-one"}]

    def state(self) -> dict:
        runner = self.runner
        return {
            "version": VERSION,
            "mode": self.config.mode,
            "server": "running" if self.accepting else "stopped",
            "runner": runner.state if runner is not None else "absent",
            "model": self.model_id,
            "queue": runner.queue_depth if runner is not None else 0,
            "tps": runner.last_tps if runner is not None else None,
            "error": self.error,
            "restart_required": self.restart_required(),
            "endpoint": self.endpoint(),
        }

    def restart_required(self) -> bool:
        """Vrai si la configuration demande une autre adresse que celle ou le serveur ecoute."""
        if self.listen_host is None or self.listen_port is None:
            return False
        return self.config.host != self.listen_host or self.config.port != self.listen_port

    def endpoint(self) -> str | None:
        """URL de l'API telle qu'un autre poste la joint. None sans serveur."""
        if self.listen_host is None or self.listen_port is None:
            return None
        if is_loopback(self.listen_host):
            return f"http://{LOCAL_HOST}:{self.listen_port}/v1"
        return f"http://{local_ip()}:{self.listen_port}/v1"

    # --- cycle de vie du modele -------------------------------------------------------------

    def ram_bytes(self) -> int:
        return self._ram_bytes()

    def local_models(self) -> list[dict]:
        return models.scan(self.config.models_dir)

    def catalog_view(self) -> dict:
        """Catalogue pour l'app : chaque modele dit s'il est installe et s'il tient dans la RAM entiere."""
        snap = self.catalog.snapshot()
        installed = {item["id"] for item in self.local_models()}
        ram = self.ram_bytes()
        views = []
        for entry in snap["models"]:
            min_ram = entry["min_ram_gb"]
            views.append(
                {
                    **entry,
                    "installed": entry["id"] in installed,
                    "fits": min_ram is None or min_ram * GIB <= ram,
                }
            )
        return {
            "models": views,
            "fetched_at": snap["fetched_at"],
            "stale": snap["stale"],
            "error": snap["error"],
        }

    # --- configuration persistee --------------------------------------------------------------

    def _save_config(self) -> None:
        """Ecrit la configuration si `config_path` est defini. Erreur d'ecriture : journal, rien de leve."""
        if self.config_path is None:
            return
        try:
            write_config(self.config, self.config_path)
        except OSError as err:
            self.activity.add("error", {"message": f"ecriture de la configuration impossible : {err}"})

    def public_config(self) -> dict:
        """La configuration telle qu'exposee en HTTP : sans les secrets."""
        data = asdict(self.config)
        for key in SECRET_KEYS:
            data.pop(key, None)
        data["models_dir"] = str(self.config.models_dir)
        data["api_key_set"] = bool(self.config.api_key)
        data["published"] = self.config.host == PUBLISHED_HOST
        return data

    def set_autoload(self, value: bool) -> None:
        with self._lock:
            self.config.autoload = value
            self._save_config()

    def update_config(self, autoload: Any = _UNSET, publish: Any = _UNSET, api_key: Any = _UNSET) -> None:
        """Applique les reglages donnes (absents = inchanges) et sauve une seule fois.

        Tout est valide avant la moindre modification : une valeur refusee ne change rien.
        `api_key` None efface la cle. Leve ValueError (message pour le client) si la demande est invalide.
        """
        if autoload is _UNSET and publish is _UNSET and api_key is _UNSET:
            raise ValueError("au moins une clé requise : autoload, publish ou api_key")
        if autoload is not _UNSET and not isinstance(autoload, bool):
            raise ValueError("autoload : un booléen attendu")
        if publish is not _UNSET and not isinstance(publish, bool):
            raise ValueError("publish : un booléen attendu")
        if api_key is not _UNSET and api_key is not None:
            if not isinstance(api_key, str) or len(api_key) < API_KEY_MIN_LENGTH:
                raise ValueError(f"api_key : une chaîne d'au moins {API_KEY_MIN_LENGTH} caractères, ou null")
        with self._lock:
            host = self.config.host
            if publish is not _UNSET:
                host = PUBLISHED_HOST if publish else LOCAL_HOST
            key = self.config.api_key if api_key is _UNSET else api_key
            if host == PUBLISHED_HOST and not key and not self.config.cluster_secret:
                raise ValueError("une clé d'API est requise pour publier")
            if autoload is not _UNSET:
                self.config.autoload = autoload
            self.config.host = host
            self.config.api_key = key
            self._save_config()

    def startup(self) -> None:
        """Recharge le modele de la configuration si l'autoload est actif. Ne leve jamais.

        Modele disparu ou trop gros : l'erreur est gardee dans `self.error`, `config.model` est conserve.
        Le catalogue charge son cache d'abord, puis se rafraichit en arriere-plan, sans attendre le reseau.
        """
        self.catalog.load_cache()
        threading.Thread(target=self.catalog.refresh, name="catalog-refresh", daemon=True).start()
        if not self.config.autoload or self.config.model is None:
            return
        try:
            self.load(self.config.model)
        except (ValueError, TooLarge) as err:
            with self._lock:
                self.error = str(err)
            self.activity.add("error", {"message": str(err)})

    def load(self, ref: str, force: bool = False) -> str:
        """Lance le chargement en arriere-plan et rend tout de suite l'id du modele.

        `ref` : id de la liste locale, ou chemin d'un dossier de modele. Refuse (`TooLarge`) un modele
        qui ne tient pas dans la RAM, sauf avec `force`. Le controle precede tout changement d'etat.
        """
        with self._lock:
            if self._loading:
                raise Busy("un chargement est deja en cours")
        path = models.resolve(self.config.models_dir, ref)
        if path is None:
            raise ValueError(f"dossier de modele introuvable : {ref}")
        local_ids = {item["id"] for item in models.scan(self.config.models_dir)}
        model_id = ref if ref in local_ids else path.name
        if not force:
            size, ram = models.folder_size(path), self.ram_bytes()
            if not models.fits(size, ram):
                raise TooLarge(size, ram)
        with self._lock:
            if self._loading:
                raise Busy("un chargement est deja en cours")
            self._loading = True
            self.activity.add("load", {"model": model_id})
            self._thread = threading.Thread(
                target=self._load_worker, args=(str(path), model_id, ref), daemon=True
            )
            self._thread.start()
        return model_id

    def _load_worker(self, path: str, model_id: str, ref: str) -> None:
        try:
            with self._lock:
                old, old_id = self.runner, self.model_id
                self.runner, self.model_id, self.model_path, self.error = None, None, None, None
            if old is not None:
                old.stop()
                self.activity.add("unload", {"model": old_id})
            runner = self.runner_factory(path)
            # Affecte avant `start` : pendant le chargement, /admin/state montre le runner `loading`.
            with self._lock:
                self.runner = runner
                self.model_id = model_id
                self.model_path = path
            try:
                runner.start(self.load_timeout_s)
            except RunnerError as err:
                with self._lock:
                    self.error = str(err)
                self.activity.add("error", {"message": str(err)})
                return
            self.activity.add("loaded", {"model": model_id})
            # Seul un chargement reussi change la configuration : la reference telle que recue.
            with self._lock:
                self.config.model = ref
                self._save_config()
        finally:
            with self._lock:
                self._loading = False

    def wait_loaded(self, timeout: float) -> bool:
        """Attend la fin du chargement en cours, au plus `timeout` s. Vrai si plus rien ne charge."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.loading

    def unload(self) -> None:
        with self._lock:
            if self._loading:
                raise Busy("un chargement est en cours")
            runner, model_id = self.runner, self.model_id
            if runner is None:
                return
            runner.stop()
            self.runner = None
            self.model_id = None
            self.model_path = None
            self.config.model = None
            self._save_config()
            self.activity.add("unload", {"model": model_id})

    def cancel(self, request_id: str | None = None) -> None:
        with self._lock:
            if self.runner is not None:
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

    def download(self, model_id: str) -> dict:
        """Lance le telechargement d'un modele du catalogue. Leve `UnknownModel` si l'id n'y est pas."""
        entry = self.catalog.get(model_id)
        if entry is None:
            raise UnknownModel(f"modèle inconnu du catalogue : {model_id}")
        return self.downloads.start(entry)

    def shutdown(self) -> None:
        """Annule un telechargement en cours, puis attend un chargement (chacun au plus 5 s).

        Appele a l'arret du serveur, avant d'arreter le runner.
        """
        self.downloads.shutdown(5)
        self.wait_loaded(5)
        with self._lock:
            runner = self.runner
        if runner is not None:
            runner.stop()

    # --- inference ----------------------------------------------------------------------------

    def generate(self, req: dict) -> Iterator[dict]:
        """Point d'entree unique de l'inference. Leve `Stopped` ou `RunnerError` avant tout flux.

        Rend les evenements du runner ; au terminal, journalise `done` ou `error`.
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("serveur arrete")
            if not self.loaded():
                raise RunnerError("aucun modele charge")
            events = self.runner.generate(req)
            self.activity.add("request", {"id": req["id"]})
        return self._relay(events, req["id"])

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
