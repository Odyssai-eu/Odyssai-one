"""Shared server state: current runner, loaded model, last error, log. No HTTP code here."""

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

# Config keys never exposed by `public_config`.
SECRET_KEYS = ("api_key", "cluster_secret")

# Registry of approved code: {resolved model path: code fingerprint}, next to the config.
TRUSTED_CODE_NAME = "trusted-code.json"

LOADED_STATES = ("ready", "busy")

# Listen addresses: publish = all interfaces; otherwise loopback only.
PUBLISHED_HOST = "0.0.0.0"
LOCAL_HOST = "127.0.0.1"

# Default value of `update_config`: setting absent from the request (distinct from None, which clears).
_UNSET: Any = object()


def is_loopback(host: str) -> bool:
    """True for an IPv4 or IPv6 loopback address, including ::ffff:127.x.x.x."""
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return addr.is_loopback


def local_ip() -> str:
    """IPv4 address of the machine on the local network. No packet sent: a connected UDP socket suffices."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
    except OSError:
        return "127.0.0.1"


class Busy(Exception):
    """A load is in progress, and the requested action must wait. Returned as 409."""


class TooLarge(Exception):
    """The model does not fit in the Mac's RAM (without `force`). Returned as 422."""

    def __init__(self, size_bytes: int, ram_bytes: int):
        super().__init__(f"model too large for RAM: {size_bytes} B, RAM {ram_bytes} B")
        self.size_bytes = size_bytes
        self.ram_bytes = ram_bytes


class Stopped(Exception):
    """The server is stopped (POST /admin/stop): no more inference. Returned as 503."""


class UntrustedCode(Exception):
    """The model contains unapproved Python code. Returned as 428.

    `files`: the model's `*.py` files, or an empty list if only a configuration `auto_map` requests the code.
    """

    def __init__(self, files: list[str]):
        super().__init__("unapproved model code: confirmation required (allow_code)")
        self.files = files


class PairingClosed(Exception):
    """No active pairing code on this master. Returned as 403 (`pairing_closed`)."""


class BadSession(Exception):
    """Unknown or expired pairing session. Returned as 403 (`bad_session`)."""


class BadCode(Exception):
    """Wrong replica proof: the pairing code is wrong. Returned as 403 (`bad_code`)."""


class LoadRefused(Exception):
    """The load is refused for a format or mode reason. Returned as 422 with `type`."""

    type = "load_refused"


class NotADecisionModel(LoadRefused):
    """Decision mode: the folder is not a recognized decision model."""

    type = "not_a_decision_model"


class FormatNeedsTorch(LoadRefused):
    """Decision mode: the format requires PyTorch, which is not bundled."""

    type = "format_needs_torch"


class DecisionBackendMissing(LoadRefused):
    """Decision mode: the interpreter carrying the backend packages is not configured."""

    type = "decision_backend_not_installed"


class DrafterBackendMissing(LoadRefused):
    """Model with a drafter (`drafter/config.json`): the interpreter carrying mlx-vlm is not configured."""

    type = "drafter_backend_not_installed"


class EmbeddingsBackendMissing(LoadRefused):
    """Embeddings model: the interpreter carrying mlx-vlm is not configured."""

    type = "embeddings_backend_not_installed"


class EmbeddingsModelIncomplete(LoadRefused):
    """Embeddings model without the config.json of one of its pooling modules: refused."""

    type = "embeddings_model_incomplete"


class EmbeddingsNotLoaded(RunnerError):
    """No embeddings model ready: returned as 503 (`no_model_loaded`)."""


class DecisionModelNeedsDecisionMode(LoadRefused):
    """Decision model loaded outside decision mode: refused."""

    type = "decision_model_needs_decision_mode"


class CompressedTensorsRefused(LoadRefused):
    """compressed-tensors checkpoint (vLLM format) of a family the MLX runner does not decode: refused."""

    type = "compressed_tensors_refused"


class SplashRecipeRefused(LoadRefused):
    """The model's `splash.json` recipe is wrong, or a model without local weights (Splash only) without
    Splash."""

    type = "splash_recipe_refused"


class NeutrinoEngineMissing(LoadRefused):
    """Neutrino-2 model without the fermion engine on this Mac: refused."""

    type = "neutrino_engine_missing"


class DecisionModelLoaded(Exception):
    """Generation inference requested in decision mode (model loaded or not). Returned as 400."""


class NotInDecisionMode(Exception):
    """Decision route requested outside decision mode. Returned as 400 `not_in_decision_mode`."""


# Decision server port: the Odyssai-one server port plus this offset.
DECISION_PORT_OFFSET = 1
# Package sets we cannot serve: PyTorch is not bundled.
TORCH_INSTALLS = ("julia", "clm")
# Environment variable: interpreter that carries mlx-vlm (d1, clef, d3, vela3 backends).
PYTHON_MLXVLM_ENV = "ODYSSAI_ONE_PYTHON_MLXVLM"


# `activity` block at rest: always present in `/admin/state`, even without a runner.
ACTIVITY_REST = {"active": 0, "waiting": 0, "prefill": None, "decode_tokens": 0, "tps": None}


def _default_decision_factory(python: str, model_dir: str, port: int, name: str) -> DecisionServer:
    return DecisionServer(python, model_dir, port, name)


# Pairing sessions on the master side: lifetime, and maximum number kept in memory.
JOIN_SESSION_TTL_S = 30.0
JOIN_SESSIONS_MAX = 8
# Hostname or IPv4 address: the master is joined via `host:port`, over plain http.
_MASTER_HOST_RE = re.compile(r"[A-Za-z0-9.\-]+")


@dataclass
class JoinSession:
    """Master-side state of a pairing in progress, between `join/start` and `join/finish`."""

    private: int
    public_server: int
    public_client: int
    expires_at: float


def _split_master(master: str) -> tuple[str, int]:
    """`host:port` -> (host, port). Raises ValueError if the form is not that one."""
    host, sep, port_text = master.rpartition(":")
    if not sep or _MASTER_HOST_RE.fullmatch(host) is None or not port_text.isdigit():
        raise ValueError("master: expected host:port form")
    port = int(port_text)
    if not 1 <= port <= 65535:
        raise ValueError(f"master: invalid port: {port}")
    return host, port


def _refusal_message(err: urllib.error.HTTPError) -> str:
    """Readable message from a master error response. Never the raw body."""
    try:
        obj = json.loads(err.read().decode("utf-8"))
        kind = obj["error"]["type"]
    except (OSError, ValueError, KeyError, TypeError):
        kind = "inconnu"
    return f"the master refused the pairing (HTTP {err.code}, {kind})"


def _post_json(url: str, payload: dict, timeout_s: float) -> dict:
    """Unsigned JSON POST to the master. Any network error, refusal or invalid response: JoinFailed."""
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read()
    except urllib.error.HTTPError as err:
        raise JoinFailed(_refusal_message(err)) from None
    except (OSError, http.client.HTTPException) as err:
        raise JoinFailed(f"master unreachable: {err}") from None
    try:
        obj = json.loads(raw.decode("utf-8"))
    except ValueError:
        raise JoinFailed("unreadable master response") from None
    if not isinstance(obj, dict):
        raise JoinFailed("unreadable master response")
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
    """Requested path for the models folder: a string, absolute after `~`, not a file.

    Does not touch the disk. Raises ValueError (message for the client).
    """
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("models_dir: a string is expected")
    path = Path(raw).expanduser()
    if not path.is_absolute():
        raise ValueError(f"models_dir: absolute path expected (or starting with ~): {raw}")
    if path.exists() and not path.is_dir():
        raise ValueError(f"models_dir: {path} exists and is not a folder")
    return path


def _create_models_dir(path: Path) -> None:
    """Creates the models folder if missing, and checks that it is writable. Raises ValueError."""
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError as err:
        raise ValueError(f"models_dir: creation impossible: {path} ({err})") from None
    if not os.access(path, os.W_OK):
        raise ValueError(f"models_dir: folder not writable: {path}")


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
        # File where the configuration is written. None: nothing is written to disk.
        self.config_path = config_path
        # Model downloads, in the models folder (reception from the master, replica mode).
        # A model installed with code is registered in the trust registry before the installation
        # is `done`.
        self.downloads = Downloads(config.models_dir, on_installed=self._trust_installed)
        # Reception of a model from the master (replica mode). The same `downloads`: one transfer at a time.
        self.puller = Puller(self.downloads, secret=lambda: self.config.cluster_secret)
        # Real address of the server, set by `make_server`. None as long as no server exists.
        self.listen_host: str | None = None
        self.listen_port: int | None = None
        self._bound_config: tuple[str, int] = (config.host, config.port)
        self.runner = runner
        self.model_id = model_id
        # Absolute folder of the loaded model: its name carries the model name, even when the id is a
        # fingerprint.
        self.model_path = model_path
        # True when the loaded model runs on the mlx-vlm runner and reads images (`vision_config`).
        self.vision = False
        # True when a decision model's probe advertises audio (`audio_encoder_config` on d1-Omni).
        self.audio = False
        # Credit the license of the loaded model requires on screen, word for word. None: none required.
        self.attribution: str | None = None
        self.error: str | None = None
        self.runner_factory = runner_factory or _default_runner_factory
        # Model with drafter or vision: mlx-vlm runner (python, model folder, drafter folder or None).
        self._drafter_runner_factory = drafter_runner_factory or _default_drafter_runner_factory
        # Continuous batching: mlx-lm runner in batch mode, for a chat model (drafter ignored).
        self._batch_runner_factory = batch_runner_factory or _default_batch_runner_factory
        # External Splash engine: auto-detected in production; disabled if a test injects its factories.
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
        # External Neutrino-2 engine (fermion): same rule as Splash, resolved before it.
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
        # Tokens served by this node: since load, and total kept next to the configuration.
        self.tokens = TokenMeter(config_path.parent / TOKENS_NAME if config_path is not None else None)
        if isinstance(runner, Runner):
            runner.on_done = self.tokens.count_done
        self.started_at = time.monotonic()
        self.accepting = True
        self._lock = threading.RLock()
        self._loading = False
        # Decision calls relayed in progress: counted in `state()["queue"]`.
        self._decide_pending = 0
        self._thread: threading.Thread | None = None
        # Trust registry: {resolved path: approved fingerprint}. Read from disk at startup.
        self._trusted: dict[str, str] = self._read_trusted()
        # Bonjour discovery (replica mode only): path to `dns-sd`, advertised name, and the two
        # processes once started. None while discovery is not running.
        self._dns_sd = dns_sd or discovery.DNS_SD
        self._node_name = node_name or socket.gethostname().removesuffix(".local")
        self.advertiser: discovery.Advertiser | None = None
        self.browser: discovery.Browser | None = None
        # Pairing on the master side: active code, and `join/start` sessions waiting for `join/finish`.
        self.pairing = Pairing()
        self.join_sessions: dict[str, JoinSession] = {}
        # Cluster replicas, seen from the master. Polling only runs if `_sync_polling` decides so.
        # Lambdas: `peers` and the secret are re-read on each round (a test can replace `peers`).
        self.replicas = Registry(
            peers=lambda: self.peers(),
            secret=lambda: self.config.cluster_secret,
            interval_s=replica_interval_s,
            on_round=lambda: self.fleet.reconcile(),
        )
        # Pushes the loaded model to the replicas (master role only, see `_load_worker`).
        self.fleet = Fleet(
            self.replicas,
            secret=lambda: self.config.cluster_secret,
            master_port=lambda: self.listen_port,
            sync_poll_s=fleet_sync_poll_s,
            load_timeout_s=fleet_load_timeout_s,
        )
        # Dispatches inference between the local runner and ready replicas (see `dispatching`).
        self.dispatcher = Dispatcher(self.replicas.list, lambda: self.loaded(), local_slots=self.runner_slots)
        # Read timeout between two blocks relayed from a replica (the connection has its own timeout).
        self.relay_timeout_s = relay_timeout_s
        # Decision models: interpreter per package set (`install` of the probe), server factory,
        # and folder probe. Defaults read the environment here, not at load time.
        if decision_pythons is None:
            decision_pythons = {"mlx": sys.executable}
            mlxvlm = os.environ.get(PYTHON_MLXVLM_ENV)
            if mlxvlm:
                decision_pythons["mlxvlm"] = mlxvlm
        self.decision_pythons = decision_pythons
        self._decision_factory = decision_factory or _default_decision_factory
        self._decision_probe = decision_probe or (lambda path: decision.probe(sys.executable, path))
        # Embeddings model: a second process (ordinary supervisor), alongside chat. Local only.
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
        """`decision` for a decision server, `chat` for a generation runner, None without a model."""
        if self.runner is None:
            return None
        return "decision" if isinstance(self.runner, DecisionServer) else "chat"

    def dispatching(self) -> bool:
        """True if this Mac dispatches inference between its runner and its replicas (master, replica,
        secret)."""
        config = self.config
        return config.role == "master" and config.mode == "replica" and bool(config.cluster_secret)

    def think_model(self) -> str | None:
        """Name used to pick the think tags: the model path, otherwise its id."""
        return self.model_path or self.model_id

    def models(self) -> list[dict]:
        items: list[dict] = []
        if self.loaded():
            entry = {
                "id": self.model_id,
                "object": "model",
                "owned_by": "odyssai-one",
                "vision": self.vision,
                "audio": self.audio,
            }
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
        """Requests the runner handles concurrently (1 without a runner)."""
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
            "audio": self.audio,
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
            "attribution": self.attribution,
            "embeddings": self._embeddings_state(),
            "batch": self._batch_state(runner),
            "activity": self._activity_state(runner),
        }

    # Fields of `state()` shown to a remote dashboard: no cluster tag, no address.
    STATUS_FIELDS = (
        "version", "mode", "role", "server", "runner", "kind", "model", "vision", "audio", "queue",
        "tps", "error", "drafter", "attribution", "embeddings", "batch", "activity", "targets",
    )  # fmt: skip

    def status(self) -> dict:
        """`GET /v1/status`: the useful state remotely, plus the build, memory and server age."""
        state = self.state()
        return {
            **{name: state[name] for name in self.STATUS_FIELDS},
            # Tokens of each known replica, whether it is serving right now or not, as the master read them
            # at the last probe: a dashboard does not have to reach the replicas itself.
            "replicas": [
                {"name": view["name"], "tokens": view.get("tokens")} for view in self.replicas.list()
            ],
            "build": sysinfo.build(),
            "memory": sysinfo.memory(),
            "tokens": self.tokens.state(),
            # Machine name: a dashboard that sees it under two addresses counts it once.
            "host": self.node_name,
            "uptime_s": round(time.monotonic() - self.started_at),
        }

    @staticmethod
    def _activity_state(runner: Runner | DecisionServer | None) -> dict:
        """`activity` of the conversation runner; idle block without a runner or with a decision server."""
        if isinstance(runner, Runner):
            return runner.activity
        return dict(ACTIVITY_REST)

    def _batch_state(self, runner: Runner | DecisionServer | None) -> bool:
        """Batch mode of the loaded conversation runner; false without a conversation runner."""
        if runner is None or isinstance(runner, DecisionServer):
            return False
        return runner.batch

    def _embeddings_state(self) -> dict | None:
        """State of the embeddings model, or None without a process or error."""
        if self.embedder is None and self.embeddings_error is None:
            return None
        state = self.embedder.state if self.embedder is not None else "error"
        # Requests in progress (active + queued): 0 without a process.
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
        """`drafter` from the `ready` event of the loaded runner, or None (no drafter, or not ready yet)."""
        if runner is None or runner.state not in LOADED_STATES:
            return None
        ready = getattr(runner, "ready", None)
        if not isinstance(ready, dict):
            return None
        drafter = ready.get("drafter")
        return drafter if isinstance(drafter, dict) else None

    def cluster_state(self) -> dict:
        """State served to other Macs: `state()` plus free disk and RAM. No key or secret."""
        return {
            **self.state(),
            "free_disk_bytes": _default_free(self.config.models_dir),
            "ram_bytes": self.ram_bytes(),
            "tokens": self.tokens.state(),
        }

    def bound(self, host: str, port: int) -> None:
        """Records the actual listen address and the configuration at that moment: `restart_required` compares
        the configuration to what it was at startup, not to the address (which may come from `--port`)."""
        self.listen_host, self.listen_port = host, port
        self._bound_config = (self.config.host, self.config.port)

    def restart_required(self) -> bool:
        """True if the configured host or port has changed since the server started."""
        if self.listen_host is None or self.listen_port is None:
            return False
        return (self.config.host, self.config.port) != self._bound_config

    def endpoint(self) -> str | None:
        """API URL as another machine reaches it. None without a server."""
        if self.listen_host is None or self.listen_port is None:
            return None
        if is_loopback(self.listen_host):
            return f"http://{LOCAL_HOST}:{self.listen_port}/v1"
        return f"http://{local_ip()}:{self.listen_port}/v1"

    # --- Bonjour discovery (replica mode) ----------------------------------------------------

    def _advertised_txt(self) -> dict:
        """Advertised TXT: the loaded model (empty otherwise), the role, the version and the cluster
        fingerprint."""
        with self._lock:
            model = self.model_id if self.loaded() else None
        return {
            "role": self.config.role,
            "version": VERSION,
            "model": model or "",
            "cluster": discovery.cluster_tag(self.config.cluster_secret),
        }

    def start_discovery(self) -> None:
        """Advertises this Mac and looks for peers. Does nothing outside `replica` mode or without a listening
        server."""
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
        """Replica polling: replica mode, master role, discovery started. Otherwise stop and clear."""
        wanted = self.browser is not None and self.config.mode == "replica" and self.config.role == "master"
        if wanted:
            self.replicas.start()
        else:
            self.replicas.stop()
            self.replicas.clear()

    def set_role(self, role: str) -> None:
        """Change the role, save, republish the Bonjour TXT, start or stop polling.

        Raises ValueError (unknown role) or Busy: the role does not change while a chat model is loaded or
        loading. Leaving the master role stops the fleet and forgets the pushed model; returning to it does
        not
        push it again, the cluster would stay on the master alone. Same role: no effect. The embeddings
        model does not count: it is local.
        """
        if role not in ROLES:
            raise ValueError(f"invalid role: {role!r} (expected: {', '.join(ROLES)})")
        with self._lock:
            if role == self.config.role:
                return
            if self._loading or self.runner is not None:
                raise Busy("a model is loaded or loading: unload it before changing role")
        if role == "replica":
            # A replica no longer pushes anything: the fleet stops and forgets the desired model.
            self.fleet.stop()
        with self._lock:
            self.config.role = role
            self._save_config()
        self._refresh_advertisement()
        self._sync_polling()

    def set_mode(self, mode: str) -> None:
        """Change the mode, save, and apply what depends on it. Raises ValueError (unknown mode) or Busy.

        Refused while a model is loaded or loading: the mode decides which models are admitted.
        Entering `replica`: discovery starts (if the server is listening). Leaving `replica`: discovery,
        polling and fleet stop.
        """
        if mode not in MODES:
            raise ValueError(f"invalid mode: {mode!r} (expected: {', '.join(MODES)})")
        with self._lock:
            if self._loading or self.runner is not None:
                raise Busy("a model is loaded or loading: unload it first")
            previous = self.config.mode
            self.config.mode = mode
            self._save_config()
        if mode == "replica":
            self.start_discovery()
        elif previous == "replica":
            self.fleet.stop()
            self._stop_discovery()

    def _refresh_advertisement(self) -> None:
        """Republish the TXT if the advertisement is running: it follows the loaded model."""
        advertiser = self.advertiser
        if advertiser is not None:
            advertiser.update(self._advertised_txt())

    def peers(self) -> list[dict]:
        """Resolved peers on the local network. Empty if discovery is not running."""
        browser = self.browser
        return browser.peers() if browser is not None else []

    # --- model lifecycle ---------------------------------------------------------------------

    def ram_bytes(self) -> int:
        return self._ram_bytes()

    def local_models(self) -> list[dict]:
        return models.scan(self.config.models_dir, trusted=self.code_trusted)

    # --- persisted configuration --------------------------------------------------------------

    def _save_config(self) -> None:
        """Write the configuration if `config_path` is set. Write error: log, nothing raised."""
        if self.config_path is None:
            return
        try:
            write_config(self.config, self.config_path)
        except OSError as err:
            self.activity.add("error", {"message": f"cannot write configuration: {err}"})

    # --- code trust registry ----------------------------------------------------------------------

    def _trusted_path(self) -> Path | None:
        return self.config_path.parent / TRUSTED_CODE_NAME if self.config_path is not None else None

    def _read_trusted(self) -> dict[str, str]:
        """Registry on disk. Missing, unreadable or malformed: empty registry, no exception."""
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
        """Writes the sorted registry atomically, with 0600 permissions. Write error: log, nothing raised.

        To be called under `_lock`.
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
            self.activity.add("error", {"message": f"cannot write the trust registry: {err}"})

    def code_trusted(self, path: Path) -> bool:
        """True if the registry records this model with the fingerprint of its code as it is now."""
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
        """Records the current code fingerprint of the model in the registry, and saves. Raises OSError if
        unreadable."""
        self._remember_code(Path(path), models.code_digest(Path(path)))

    def _remember_code(self, path: Path, digest: str) -> None:
        with self._lock:
            self._trusted[str(path.resolve())] = digest
            self._write_trusted()

    def _trust_installed(self, path: Path, entry: dict) -> None:
        """Download callback: the freshly installed model is recorded in the registry."""
        self.trust_code(path)

    def public_config(self) -> dict:
        """The configuration as exposed over HTTP: without the secrets."""
        data = asdict(self.config)
        for key in SECRET_KEYS:
            data.pop(key, None)
        data["models_dir"] = str(self.config.models_dir)
        data["api_key_set"] = bool(self.config.api_key)
        data["published"] = self.config.host == PUBLISHED_HOST
        return data

    # --- pairing and cluster secret --------------------------------------------------------------

    def set_cluster_secret(self, secret: str | None) -> None:
        """Sets (or clears, with None) the cluster secret, saves, and republishes the Bonjour TXT."""
        with self._lock:
            self.config.cluster_secret = secret
            self._save_config()
        self._refresh_advertisement()

    def _prune_join_sessions(self, now: float) -> None:
        """Removes expired sessions. To be called under `_lock`."""
        for session_id in [k for k, s in self.join_sessions.items() if s.expires_at <= now]:
            del self.join_sessions[session_id]

    def start_join(self, client_public: int) -> tuple[str, int]:
        """Master side, `join/start`: opens a session. Returns (identifier, server public key).

        Raises `PairingClosed` if there is no active code.
        """
        with self._lock:
            if self.pairing.active_code() is None:
                raise PairingClosed("no active pairing code")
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
        """Master side, `join/finish`: verifies the replica's proof, returns the proof and the sealed secret.

        A session is only used once. Wrong proof: code failure, session destroyed (`BadCode`).
        Raises `BadSession` (unknown or expired) or `PairingClosed` (no active code left).
        """
        with self._lock:
            self._prune_join_sessions(time.time())
            session = self.join_sessions.pop(session_id, None)
            if session is None:
                raise BadSession("unknown or expired pairing session")
            code = self.pairing.active_code()
            if code is None:
                raise PairingClosed("no active pairing code")
            shared = dh_shared(session.private, session.public_client)
            key = session_key(shared, code, session.public_client, session.public_server)
            if not hmac.compare_digest(client_proof.encode("utf-8"), proof(key, "client").encode("ascii")):
                self.pairing.record_failure()
                raise BadCode("incorrect pairing code")
            if not self.config.cluster_secret:
                self.set_cluster_secret(new_secret())
            self.pairing.consume()
            return {"proof": proof(key, "server"), "sealed": seal(key, self.config.cluster_secret)}

    def join_cluster(self, master: str, code: str, timeout_s: float = 10) -> None:
        """Replica side: pairs with the master `host:port` using the displayed code, then sets the secret.

        The code and the secret are never sent in clear. Raises ValueError (shape of `master`) or
        `JoinFailed` (network, refusal, invalid master proof).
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
                raise ValueError("session: string expected")
            shared = dh_shared(private, server_public)
        except (KeyError, TypeError, ValueError) as err:
            raise JoinFailed(f"invalid master response: {err}") from None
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
            raise JoinFailed("invalid master proof: incorrect pairing code or spoofed master")
        try:
            secret = unseal(key, finished.get("sealed"))
        except (TypeError, ValueError) as err:
            raise JoinFailed(f"invalid sealed secret: {err}") from None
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
        """Applies the given settings (absent = unchanged) and saves once.

        Everything is validated before any change: a rejected value changes nothing.
        `api_key` None clears the key; a string is stripped of surrounding whitespace and stored as is.
        The key is optional, even for publishing. `models_dir`: path to the models folder, takes effect
        immediately, without restart. `batch`: continuous batching; it only changes when idle (raises `Busy`
        if a
        model is loaded or loading and the value changes). Raises ValueError (message for the
        client) if the request is invalid.
        """
        if all(value is _UNSET for value in (autoload, publish, api_key, models_dir, batch)):
            raise ValueError("at least one key required: autoload, publish, api_key, models_dir or batch")
        if autoload is not _UNSET and not isinstance(autoload, bool):
            raise ValueError("autoload: a boolean expected")
        if publish is not _UNSET and not isinstance(publish, bool):
            raise ValueError("publish: a boolean expected")
        if batch is not _UNSET and not isinstance(batch, bool):
            raise ValueError("batch: a boolean expected")
        if api_key is not _UNSET and api_key is not None:
            if not isinstance(api_key, str):
                raise ValueError("api_key: a non-empty string, or null")
            api_key = api_key.strip()
            if not api_key:
                raise ValueError("api_key: a non-empty string, or null")
        folder = None if models_dir is _UNSET else _models_dir_path(models_dir)
        with self._lock:
            changes_batch = batch is not _UNSET and batch != self.config.batch
            if changes_batch and (self._loading or self.runner is not None):
                raise Busy("a model is loaded or loading: unload it before changing this setting")
            host = self.config.host
            if publish is not _UNSET:
                host = PUBLISHED_HOST if publish else LOCAL_HOST
            key = self.config.api_key if api_key is _UNSET else api_key
            if folder is not None:
                if self.downloads.busy:
                    raise ValueError("models_dir: a model transfer is in progress, retry later")
                _create_models_dir(folder)
                try:
                    self.downloads.set_models_dir(folder)
                except DownloadBusy as err:
                    raise ValueError(f"models_dir: {err}") from None
                self.config.models_dir = folder
            if autoload is not _UNSET:
                self.config.autoload = autoload
            if batch is not _UNSET:
                self.config.batch = batch
            self.config.host = host
            self.config.api_key = key
            self._save_config()

    def startup(self) -> None:
        """Reloads the configured model if autoload is active. Never raises.

        Model missing or too large: the error is kept in `self.error`, `config.model` is preserved.
        The models folder is created if missing: the user must be able to open it on first
        launch. A creation failure does not prevent the server from starting.
        """
        try:
            self.config.models_dir.mkdir(parents=True, exist_ok=True)
        except OSError as err:
            self.activity.add("error", {"message": f"models folder: creation failed ({err})"})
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
        """Classifies the folder by mode. Returns (interpreter, port) for a decision model, None for
        a generation runner. Raises `LoadRefused` if the mode and folder do not match.
        """
        probe = self._decision_probe(str(path))
        backend, install = probe.get("backend"), probe.get("install")
        if self.config.mode == "decision":
            if probe.get("ok") is not True:
                raise NotADecisionModel(
                    str(probe.get("error") or "folder not recognized as a decision model")
                )
            if install in TORCH_INSTALLS:
                raise FormatNeedsTorch(
                    f"backend {backend}: format {install}, which requires PyTorch (not bundled)"
                )
            python = self.decision_pythons.get(install)
            if python is None:
                hint = f" (variable {PYTHON_MLXVLM_ENV})" if install == "mlxvlm" else ""
                raise DecisionBackendMissing(
                    f"backend {backend}: packages {install} required, no interpreter configured{hint}"
                )
            return python, self.config.port + DECISION_PORT_OFFSET
        if probe.get("ok") is True:
            raise DecisionModelNeedsDecisionMode(
                f"decision model (backend {backend}): switch to decision mode before loading it"
            )
        return None

    def _loader_ignores_model_code(self, path: Path, decision_target: tuple[str, int] | None) -> bool:
        """True if this load cannot execute any file from the model folder (see
        `decision.NO_MODEL_CODE_BACKENDS`): code confirmation is then pointless."""
        if decision_target is None:
            return False
        return self._decision_probe(str(path)).get("backend") in NO_MODEL_CODE_BACKENDS

    def _embed_occupied(self) -> bool:
        """True if an embeddings model is loaded or loading (its RAM counts). Called under `_lock`."""
        if self._embed_loading:
            return True
        return self.embedder is not None and self.embedder.state in ("loading",) + LOADED_STATES

    def _load_embeddings(self, path: Path, ref: str, force: bool, allow_code: bool) -> str:
        """Starts loading an embeddings model in the background, without touching chat. Returns its id."""
        with self._lock:
            if self._embed_loading:
                raise Busy("an embeddings load is already in progress")
        refusal = models.embeddings_refusal(path)
        if refusal is not None:
            raise EmbeddingsModelIncomplete(refusal)
        python = self.decision_pythons.get("mlxvlm")
        if python is None:
            raise EmbeddingsBackendMissing(
                "embeddings model: it requires mlx-vlm, whose interpreter is not configured "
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
                raise Busy("an embeddings load is already in progress")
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
                        self.embeddings_error = f"cannot fingerprint code: {err}"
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
            # Set before `start`: during loading, the state shows the `loading` process.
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
                raise Busy("an embeddings load is in progress")
            embedder, model_id = self.embedder, self.embeddings_id
            if embedder is not None:
                embedder.stop()
                self.activity.add("unload", {"model": model_id, "kind": "embeddings"})
            self.embedder, self.embeddings_id, self.embeddings_path = None, None, None
            self.embeddings_error = None
            self.config.embeddings_model = None
            self._save_config()

    def _external_target(self, path: Path) -> neutrino.NeutrinoTarget | splash.SplashTarget | None:
        """External engine serving `path`: Neutrino-2 first, then Splash. None: Odyssai-one runner.

        Raises `NeutrinoEngineMissing` or `SplashRecipeRefused` (load refused).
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
        """Starts loading in the background and immediately returns the model id.

        `ref`: id from the local list, or path to a model folder. The probe classifies the folder according to
        the mode (`LoadRefused` if it is not the right mode or format). Refuses (`TooLarge`) a model
        that does not fit in RAM, unless `force` is set. Refuses (`UntrustedCode`) a model whose code
        is not in the trust registry (current fingerprint), unless `allow_code` is set. All these checks
        precede any state change. `batch`: batch mode for this load; None uses the
        `config.batch` setting. Batch only applies to a chat model: embeddings and decision load
        as before.
        """
        path = models.resolve(self.config.models_dir, ref)
        if path is None:
            raise ValueError(f"model folder not found: {ref}")
        if models.is_embeddings(path):
            return self._load_embeddings(path, ref, force, allow_code)
        with self._lock:
            if self._loading:
                raise Busy("a load is already in progress")
        decision_target = self._decision_target(path)
        external = self._external_target(path) if decision_target is None else None
        # Generation by an Odyssai-one runner (neither decision nor external engine).
        internal = decision_target is None and external is None
        splash_only = (path / splash.RECIPE_FILE).is_file() and not (path / "config.json").is_file()
        if internal and splash_only:
            raise SplashRecipeRefused(
                f"this model has no local weights ({splash.RECIPE_FILE}): "
                "it requires Splash, not found on this Mac"
            )
        if external is None:
            refusal = models.compressed_tensors_refusal(path)
            if refusal is not None:
                raise CompressedTensorsRefused(refusal)
        batch_mode = (self.config.batch if batch is None else batch) and internal
        # Batch goes through the mlx-lm runner. A model that mlx-lm cannot build (Qwen4, ...) loads
        # without batch, on its usual runner, instead of crashing the runner at startup.
        batch_ignored = batch_mode and not models.mlx_lm_knows(path)
        if batch_ignored:
            batch_mode = False
        # Generation model with drafter or vision: (mlx-vlm interpreter, drafter folder or None),
        # resolved once here. A vision model runs on mlx-vlm even without a drafter. In batch, the model goes
        # through the mlx-lm runner: drafter and vision are ignored. With Splash, Splash handles vision and
        # DFlash2.
        drafter: tuple[str, str | None] | None = None
        draft_dir = models.drafter_dir(path) if internal and not batch_mode else None
        vision = internal and not batch_mode and models.is_vision(path)
        if draft_dir is not None or vision:
            python_mlxvlm = self.decision_pythons.get("mlxvlm")
            if python_mlxvlm is None:
                if draft_dir is not None:
                    message = (
                        "this model has a drafter (drafter/config.json): it requires mlx-vlm, whose "
                        f"interpreter is not configured (variable {PYTHON_MLXVLM_ENV})"
                    )
                else:
                    message = (
                        "this model reads images: it requires mlx-vlm, whose "
                        f"interpreter is not configured (variable {PYTHON_MLXVLM_ENV})"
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
                raise Busy("a load is already in progress")
            self._loading = True
            detail = {"model": model_id}
            if batch_ignored:
                detail["batch"] = "ignored: mlx-lm does not know this type of model"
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
            # With `allow_code`, the fingerprint is taken before the runner: it covers the approved code.
            digest: str | None = None
            if allow_code:
                try:
                    digest = models.code_digest(Path(path))
                except OSError as err:
                    with self._lock:
                        self.error = f"code fingerprint failed: {err}"
                    self.activity.add("error", {"message": self.error})
                    return
            with self._lock:
                old, old_id = self.runner, self.model_id
                self.runner, self.model_id, self.model_path, self.error = None, None, None, None
                self.vision = False
                self.audio = False
                self.attribution = None
            if old is not None:
                try:
                    old.stop()
                except (RunnerError, DecisionError) as err:
                    # Old runner stuck in the kernel: no loading on a GPU that no longer responds.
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
            # Assign before `start`: during loading, /admin/state shows the runner as `loading`.
            # Vision and audio: a decision model whose probe advertises them, or a Splash
            # (except Flint) / mlx-vlm runner on a generation model that reads images.
            if decision_target is not None:
                probe = self._decision_probe(path)
                vision = probe.get("vision") is True
                audio = probe.get("audio") is True
            else:
                vision = models.is_vision(path) and (
                    (isinstance(external, splash.SplashTarget) and external.family != "Flint")
                    or (not batch and drafter is not None)
                )
                audio = False
            with self._lock:
                self.runner = runner
                self.model_id = model_id
                self.model_path = path
                self.vision = vision
                self.audio = audio
                self.attribution = (
                    neutrino.ATTRIBUTION if isinstance(external, neutrino.NeutrinoTarget) else None
                )
            try:
                runner.start(self.load_timeout_s)
            except (RunnerError, DecisionError) as err:
                with self._lock:
                    self.error = str(err)
                self.activity.add("error", {"message": str(err)})
                return
            self.activity.add("loaded", {"model": model_id})
            self.tokens.reset_load()
            # Only a successful load changes the configuration: the reference as received.
            with self._lock:
                self.config.model = ref
                self._save_config()
                # Successful load with `allow_code`: the code as approved is recorded in the registry.
                if digest is not None:
                    self._remember_code(Path(path), digest)
            loaded = True
        finally:
            with self._lock:
                self._loading = False
            self._refresh_advertisement()
        # Outside loading: the manifest may hash large files without blocking a load or an unload.
        # A decision model is never sent to replicas.
        if loaded and self.config.role == "master" and decision_target is None:
            self._propagate(Path(path), batch)

    def _shareable_id(self, path: Path) -> str | None:
        """Id of the `models_dir` model installed at `path`, or None: the master only serves those."""
        target = path.resolve()
        for item in models.scan(self.config.models_dir):
            if Path(item["path"]).resolve() == target:
                return item["id"]
        return None

    def _propagate(self, path: Path, batch: bool = False) -> None:
        """Master: pushes the loaded model to the replicas, with its effective batch mode. I/O error:
        log, replicas refused."""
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
            self.activity.add("error", {"message": f"propagation to replicas impossible: {err}"})
            self.fleet.refuse("manifest_unreadable")

    def wait_loaded(self, timeout: float) -> bool:
        """Waits for the current load to finish, at most `timeout` s. True if nothing is loading anymore."""
        thread = self._thread
        if thread is not None:
            thread.join(timeout)
        return not self.loading

    def unload(self, kind: str | None = None) -> None:
        """`None` or `chat`: generation model. `embeddings`: embeddings model. Anything else: error."""
        if kind not in (None, "chat", "embeddings"):
            raise ValueError(f"invalid kind: {kind!r} (expected: chat or embeddings)")
        if kind == "embeddings":
            self._unload_embeddings()
            return
        with self._lock:
            if self._loading:
                raise Busy("a load is in progress")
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
                self.audio = False
                self.attribution = None
                self.config.model = None
                self._save_config()
                self.activity.add("unload", {"model": model_id})
        if runner is not None:
            self._refresh_advertisement()
        # Master: the replicas unload too. Their failure does not fail the master's.
        if self.config.role == "master":
            self.fleet.unload_all()

    def cancel(self, request_id: str | None = None) -> None:
        with self._lock:
            if self.kind == "chat":  # a decision server has no generation to cancel
                self.runner.cancel(request_id)
            self.activity.add("cancel", {"id": request_id})

    def stop(self) -> None:
        """Refuses new inferences; the model stays loaded."""
        with self._lock:
            self.accepting = False
            self.activity.add("stop")

    def start(self) -> None:
        with self._lock:
            self.accepting = True
            self.activity.add("start")

    def shutdown(self) -> None:
        """Cancels an in-progress download, then waits for a load (each at most 5 s).

        Called on server shutdown, before stopping the runner.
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
        """Single entry point for inference. Raises `Stopped` or `RunnerError` before any stream.

        Yields the runner's events; at the terminal, logs `done` or `error`.
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("server stopped")
            if self.config.mode == "decision":
                raise DecisionModelLoaded(
                    "decision mode: the decision model is served via /v1/systemone or /v1/evaluate, "
                    "not via generation"
                )
            if not self.loaded():
                raise RunnerError("no model loaded")
            events = self.runner.generate(req)
            self.activity.add("request", {"id": req["id"]})
        return self._relay(events, req["id"])

    def embed(self, inputs: list[str]) -> dict:
        """Vectors for `inputs` from the embeddings process. Yields the `done` event (+ `model`).

        Raises `Stopped`, `EmbeddingsNotLoaded` (nothing ready, before sending), or `RunnerError` (process
        error).
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("server stopped")
            embedder, model_id = self.embedder, self.embeddings_id
            if embedder is None or embedder.state not in LOADED_STATES:
                raise EmbeddingsNotLoaded("no embeddings model loaded")
            request_id = "emb-" + uuid.uuid4().hex
            events = embedder.generate({"id": request_id, "input": inputs})
            self.activity.add("request", {"id": request_id, "kind": "embeddings", "inputs": len(inputs)})
        for event in events:
            kind = event.get("event")
            if kind == "done":
                self.activity.add("done", {"id": request_id, "kind": "embeddings", "inputs": len(inputs)})
                return {**event, "model": model_id}
            if kind == "error":
                message = str(event.get("error", "runner error"))
                self.activity.add("error", {"id": request_id, "kind": "embeddings", "message": message})
                raise RunnerError(message)
        raise RunnerError("the embeddings process did not respond")

    def decide(self, path: str, raw_body: bytes, content_type: str | None) -> tuple[int, str, bytes]:
        """Relays a decision request to the decision server. Returns (status, Content-Type, body).

        Raises `Stopped` (server stopped), `NotInDecisionMode`, `RunnerError` (no decision model
        ready), or re-raises `DecisionError` (server unreachable) after logging it.
        """
        with self._lock:
            if not self.accepting:
                raise Stopped("server stopped")
            if self.config.mode != "decision":
                raise NotInDecisionMode("decision routes are only served in decision mode")
            runner = self.runner
            if self.kind != "decision" or runner.state != "ready":
                raise RunnerError("no decision model ready")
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
                pass  # response without a JSON object: nothing to count
        return status, ctype, body

    def _relay(self, events: Iterator[dict], request_id: str) -> Iterator[dict]:
        for event in events:
            kind = event.get("event")
            # Log before yielding the terminal event: it is written even if the consumer stops there.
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
                    "error", {"id": request_id, "message": str(event.get("error", "runner error"))}
                )
            yield event
