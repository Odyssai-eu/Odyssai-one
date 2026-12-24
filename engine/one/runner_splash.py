"""Runner Splash : pont JSONL (protocole Odyssai-one) vers un serveur externe `splash serve`.

Bibliotheque standard seule. Lance `splash serve` sur un port loopback libre dans son propre groupe
de processus, relaie jusqu'a `RUNNER_SLOTS` requetes `gen` en parallele vers `/v1/chat/completions`,
traduit les trames SSE (texte, reflexion, appels d'outil, usage et cache) en evenements JSONL, et
arrete proprement le groupe Splash sur `stop` ou fin de stdin.

Le runner ne survit pas a Splash : si `splash serve` meurt en service, il sort aussitot en code 1. Le
superviseur traite alors cette fin comme celle de tout autre runner.

La recette `splash.json` du dossier du modele (voir `one.splash`) ajoute ses options a `splash serve` et peut
nommer un modele du Hub, que Splash sert alors a la place des poids du dossier, sans `--model-dir` ni
`--draft-model`. Si elle donne `--max-concurrent-requests` ou une option du cache SSD, elle remplace la valeur
du pont.

Environnement :
    RUNNER_MODEL          dossier local du modele (requis)
    RUNNER_MODEL_ID       identifiant expose a Splash (defaut : nom du dossier)
    RUNNER_SPLASH_BIN     chemin du lanceur `splash` (requis)
    RUNNER_DRAFT_MODEL    dossier local du brouillon DFlash2 (requis sans modele du Hub)
    RUNNER_SPLASH_CACHE   dossier du cache SSD persistant (optionnel)
    RUNNER_SPLASH_DISK    plafond disque du cache SSD, ex. `16G` ou `0` (defaut : `16G`)
    RUNNER_SLOTS          requetes concurrentes max passees a Splash (defaut : 4)
"""

from __future__ import annotations

import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from one.splash import (
    CACHE_OPTIONS,
    CONCURRENCY_OPTION,
    DEFAULT_CACHE_SIZE,
    SPLASH_SLOTS,
    RecipeError,
    SplashRecipe,
    read_recipe,
)

# Delai d'attente maximal pour que Splash termine son echauffement (secondes).
STARTUP_WAIT_S = 540.0
POLL_INTERVAL_S = 0.25
STOP_GRACE_S = 5.0
# Delai laisse aux dernieres lignes de Splash pour passer sur stderr apres sa mort.
DRAIN_WAIT_S = 1.0
STDERR_TAIL = 30


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _emit(stdout, lock: threading.Lock, event: dict) -> None:
    line = json.dumps(event, ensure_ascii=False) + "\n"
    with lock:
        stdout.write(line)
        stdout.flush()


def _note(stderr, message: str, runner: str = "runner_splash") -> None:
    stderr.write(f"{runner}: {message}\n")
    stderr.flush()


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


def build_splash_body(req: dict, model_id: str) -> dict:
    """Traduit une commande JSONL `gen` d'Odyssai-one en corps OpenAI pour `splash serve`."""
    body: dict = {
        "model": model_id,
        "messages": req["messages"],
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    for key in ("tools", "tool_choice", "temperature", "top_p", "top_k", "min_p", "stop", "max_tokens"):
        if req.get(key) is not None:
            body[key] = req[key]
    enable_thinking = req.get("enable_thinking")
    effort = req.get("reasoning_effort")
    if enable_thinking is False:
        body["reasoning_effort"] = "none"
    elif isinstance(effort, str) and effort:
        body["reasoning_effort"] = effort
    return body


def _merge_tool_delta(accum: dict[int, dict], delta: dict) -> dict:
    """Accumule un fragment `tool_calls` OpenAI et rend le delta normalise pour `tool_delta`."""
    idx = int(delta.get("index", 0))
    fn = delta.get("function") or {}
    frag = fn.get("arguments") or ""
    existing = accum.get(idx)
    if existing is None:
        call_id = delta.get("id") or f"call_{secrets.token_hex(6)}"
        name = fn.get("name") or ""
        existing = {
            "id": call_id,
            "type": delta.get("type") or "function",
            "function": {"name": name, "arguments": ""},
        }
        accum[idx] = existing
        out = {
            "index": idx,
            "id": call_id,
            "type": existing["type"],
            "function": {"name": name, "arguments": frag},
        }
    else:
        if fn.get("name") and not existing["function"]["name"]:
            existing["function"]["name"] = fn["name"]
        out = {"index": idx, "function": {"arguments": frag}}
    existing["function"]["arguments"] += frag
    return out


def http_error_event(rid: str, status: int, body: str, engine: str = "splash") -> dict:
    """Evenement `error` d'une reponse non 200 du moteur externe `engine`.

    Un 400 est un refus de la requete du client (prompt plus long que le contexte...) : l'evenement garde
    le statut, le message, le type et le code de Splash, que le serveur rend tels quels. Autre statut :
    erreur du runner (500).
    """
    event: dict = {"event": "error", "id": rid, "error": f"{engine} HTTP {status}: {body[:400]}"}
    if status != 400:
        return event
    event["status"] = 400
    try:
        err = json.loads(body).get("error")
    except (ValueError, AttributeError):
        err = None
    if isinstance(err, dict):
        event["error"] = str(err.get("message") or event["error"])
        event["type"] = str(err.get("type") or "invalid_request_error")
        if err.get("code"):
            event["code"] = str(err["code"])
    return event


class SplashBackend:
    """Cycle de vie du sous-processus `splash serve` et appels HTTP sur loopback.

    Sous-classable pour un autre moteur OpenAI-compatible (voir `runner_neutrino`) : `ENGINE` nomme le
    moteur dans les messages et le journal, `RUNNER` le runner dans les notes ; `_build_command`,
    `_process_env` et `ready_event` se redefinissent.
    """

    ENGINE = "splash"
    RUNNER = "runner_splash"

    def __init__(
        self,
        splash_bin: str,
        model_path: str,
        model_id: str,
        draft_path: str | None,
        cache_dir: str | None = None,
        cache_size: str = DEFAULT_CACHE_SIZE,
        max_concurrent: int = SPLASH_SLOTS,
        recipe: SplashRecipe | None = None,
    ):
        self.splash_bin = splash_bin
        self.model_path = model_path
        self.recipe = recipe = recipe or SplashRecipe()
        # Splash repond sous l'id qu'il sert : celui du Hub, ou celui passe avec `--model-dir`.
        self.model_id = recipe.hub_model or model_id
        self.draft_path = draft_path
        self.cache_dir = cache_dir
        self.cache_size = cache_size
        self.max_concurrent = max_concurrent
        self.port: int = 0
        self.api_key: str = secrets.token_hex(24)
        self._proc: subprocess.Popen[str] | None = None
        self._drain: threading.Thread | None = None
        self._tail: list[str] = []
        self._tail_lock = threading.Lock()
        self._active_lock = threading.Lock()
        self._sockets: dict[str, socket.socket] = {}
        self._cancelled: set[str] = set()

    def _build_command(self, port: int) -> list[str]:
        cmd = [self.splash_bin, "serve", "--model", self.model_id]
        if self.recipe.hub_model is None:
            cmd.extend(["--model-dir", self.model_path, "--draft-model", str(self.draft_path)])
        cmd.extend(
            [
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--api-key",
                self.api_key,
                "--idle-release",
                "off",
                "--no-webui",
            ]
        )
        names = self.recipe.names()
        if CONCURRENCY_OPTION not in names:
            cmd.extend([CONCURRENCY_OPTION, str(self.max_concurrent)])
        if names & CACHE_OPTIONS:
            pass  # la recette regle seule le cache SSD
        elif self.cache_size == "0":
            cmd.extend(["--max-cache-disk", "0"])
        elif self.cache_dir:
            Path(self.cache_dir).mkdir(parents=True, exist_ok=True)
            cmd.extend(
                [
                    "--persistent-cache",
                    "--cache-dir",
                    self.cache_dir,
                    "--max-cache-disk",
                    self.cache_size,
                ]
            )
        cmd.extend(self.recipe.serve_args)
        return cmd

    def _drain_logs(self, proc: subprocess.Popen[str], stderr) -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            with self._tail_lock:
                self._tail.append(line)
                del self._tail[:-STDERR_TAIL]
            stderr.write(f"[{self.ENGINE}] {line}")
            stderr.flush()

    def _process_env(self) -> dict[str, str] | None:
        """Environnement de `splash serve` : None pour hériter de celui du runner."""
        return None

    def ready_event(self, load_s: float) -> dict:
        """Evenement `ready` publie quand le moteur repond sur `/v1/models`."""
        return {
            "event": "ready",
            "rank": 0,
            "size": 1,
            "load_s": load_s,
            "speculative": True,
            "mtp": False,
            "drafter": {"kind": "dflash2"},
            "backend": "splash",
        }

    def start(self, stderr, timeout_s: float = STARTUP_WAIT_S) -> float:
        """Demarre `splash serve` et attend `/v1/models`. Rend la duree de chargement."""
        debut = time.monotonic()
        self.port = _free_port()
        cmd = self._build_command(self.port)
        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
            env=self._process_env(),
        )
        self._proc = proc
        self._drain = threading.Thread(target=self._drain_logs, args=(proc, stderr), daemon=True)
        self._drain.start()

        url = f"http://127.0.0.1:{self.port}/v1/models"
        headers = {"Authorization": f"Bearer {self.api_key}"}
        deadline = debut + timeout_s
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                with self._tail_lock:
                    detail = "".join(self._tail).strip()
                raise RuntimeError(f"{self.ENGINE} s'est arrete (code {proc.returncode}) : {detail}")
            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=2) as resp:
                    if resp.status == 200:
                        return round(time.monotonic() - debut, 3)
            except (urllib.error.URLError, OSError, http.client.HTTPException):
                pass
            time.sleep(POLL_INTERVAL_S)
        self.stop()
        raise RuntimeError(f"delai depasse ({timeout_s}s) en attendant {self.ENGINE}")

    def wait_death(self) -> int | None:
        """Attend la fin de Splash. Rend son code s'il est mort de lui-meme, None si `stop` l'a arrete.

        Splash relance seul son moteur natif : la fin de `splash serve` est donc definitive.
        """
        proc = self._proc
        if proc is None:
            return None
        code = proc.wait()
        if self._proc is not proc:
            return None
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # un moteur natif orphelin garderait la memoire du modele
        except OSError:
            pass  # plus personne dans le groupe
        if self._drain is not None:
            self._drain.join(timeout=DRAIN_WAIT_S)
        return code

    def stop(self) -> None:
        """Arrete proprement tout le groupe de processus Splash (SIGTERM puis SIGKILL)."""
        proc = self._proc
        self._proc = None
        if proc is None or proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except OSError:
            proc.terminate()
        try:
            proc.wait(timeout=STOP_GRACE_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except OSError:
                proc.kill()
            proc.wait(timeout=5)

    def cancel(self, rid: str) -> None:
        """Interrompt la requete HTTP active `rid` : coupe la socket pour annuler cote moteur.

        `shutdown` et non `conn.close` : si le moteur repond `Connection: close`, http.client a deja lache la
        connexion et la reponse garde la socket ouverte.
        """
        with self._active_lock:
            self._cancelled.add(rid)
            sock = self._sockets.get(rid)
            if sock is not None:
                try:
                    sock.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass

    def stream_chat(self, req: dict, emit) -> None:
        """Execute une requete `gen` sur Splash et emet les evenements JSONL jusqu'au terminal."""
        rid = str(req["id"])
        body = json.dumps(build_splash_body(req, self.model_id), ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=600)
        with self._active_lock:
            if rid in self._cancelled:
                self._cancelled.discard(rid)
                emit({"event": "done", "id": rid, "finish_reason": "cancelled", "ntoks": 0})
                return

        t0 = time.perf_counter()
        t_first: float | None = None
        ntoks = 0
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens: int | None = None
        finish_reason = "stop"
        tool_accum: dict[int, dict] = {}
        try:
            conn.connect()
            with self._active_lock:
                if rid in self._cancelled:
                    raise ConnectionAbortedError("requete annulee")
                self._sockets[rid] = conn.sock
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace").strip()
                emit(http_error_event(rid, resp.status, err_body, self.ENGINE))
                return

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                payload_text = line[5:].strip()
                if payload_text == "[DONE]":
                    break
                try:
                    chunk = json.loads(payload_text)
                except ValueError:
                    continue
                if "error" in chunk and isinstance(chunk["error"], dict):
                    msg = chunk["error"].get("message") or str(chunk["error"])
                    emit({"event": "error", "id": rid, "error": str(msg)})
                    return
                usage = chunk.get("usage")
                if isinstance(usage, dict):
                    if isinstance(usage.get("prompt_tokens"), int):
                        prompt_tokens = usage["prompt_tokens"]
                    if isinstance(usage.get("completion_tokens"), int):
                        completion_tokens = usage["completion_tokens"]
                    details = usage.get("prompt_tokens_details")
                    if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
                        cached_tokens = details["cached_tokens"]
                    elif isinstance(usage.get("cached_tokens"), int):
                        cached_tokens = usage["cached_tokens"]
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                if choice.get("finish_reason"):
                    finish_reason = str(choice["finish_reason"])
                delta = choice.get("delta") or {}
                reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning") or ""
                content_piece = delta.get("content") or ""
                if reasoning_piece or content_piece:
                    if t_first is None:
                        t_first = time.perf_counter()
                    ntoks += 1
                    ev: dict = {"event": "token", "id": rid, "ntoks": ntoks}
                    if reasoning_piece:
                        ev["reasoning"] = reasoning_piece
                    if content_piece:
                        ev["content"] = content_piece
                    emit(ev)
                for tc in delta.get("tool_calls") or ():
                    if t_first is None:
                        t_first = time.perf_counter()
                    ntoks += 1
                    merged = _merge_tool_delta(tool_accum, tc)
                    emit({"event": "tool_delta", "id": rid, "ntoks": ntoks, "call": merged})
            with self._active_lock:
                if rid in self._cancelled:  # la socket coupee se lit comme une fin de flux
                    raise ConnectionAbortedError("requete annulee")
        except Exception as err:
            with self._active_lock:
                cancelled = rid in self._cancelled
            if cancelled:
                emit(
                    {
                        "event": "done",
                        "id": rid,
                        "finish_reason": "cancelled",
                        "ntoks": ntoks,
                        "prompt_tokens": prompt_tokens,
                        "cached_tokens": cached_tokens,
                    }
                )
                return
            emit({"event": "error", "id": rid, "error": _one_line(err)})
            return
        finally:
            with self._active_lock:
                self._sockets.pop(rid, None)
                self._cancelled.discard(rid)
            try:
                conn.close()
            except OSError:
                pass

        final_ntoks = completion_tokens if completion_tokens is not None else ntoks
        elapsed = (time.perf_counter() - t_first) if t_first is not None else (time.perf_counter() - t0)
        tps = round(final_ntoks / elapsed, 1) if final_ntoks > 0 and elapsed > 0 else None
        tool_calls = [tool_accum[i] for i in sorted(tool_accum)]
        done: dict = {
            "event": "done",
            "id": rid,
            "finish_reason": "tool_calls" if tool_calls else finish_reason,
            "ntoks": final_ntoks,
            "prompt_tokens": prompt_tokens,
            "cached_tokens": cached_tokens,
            "tool_calls": tool_calls,
            "tool_calls_streamed": len(tool_calls),
        }
        if tps is not None:
            done["tps"] = tps
        emit(done)


class Terminated(BaseException):
    """SIGTERM recu : sort de `serve` par son `finally`, qui arrete Splash."""


def _on_sigterm(signum, frame) -> None:
    # Quitter l'app envoie SIGTERM au serveur et a ses sous-processus (`Process.terminate`), donc ici.
    # Splash vit dans son propre groupe : sans cet arret il resterait orphelin, le modele en memoire.
    signal.signal(signal.SIGTERM, signal.SIG_IGN)  # un second SIGTERM n'interrompt pas l'arret
    raise Terminated


def serve(backend: SplashBackend, stdin, stdout, stderr) -> int:
    """Demarre Splash, sert les commandes JSONL en parallele, puis arrete Splash proprement, y compris
    sur `Terminated` (SIGTERM, voir `main`)."""
    out_lock = threading.Lock()

    def emit(event: dict) -> None:
        _emit(stdout, out_lock, event)

    try:
        return _serve(backend, stdin, emit, stderr)
    finally:
        backend.stop()


def _serve(backend: SplashBackend, stdin, emit, stderr) -> int:
    def note(message: str) -> None:
        _note(stderr, message, backend.RUNNER)

    try:
        load_s = backend.start(stderr)
    except Exception as err:
        note(f"demarrage impossible ({type(err).__name__}) : {_one_line(err)}")
        return 1

    emit(backend.ready_event(load_s))

    def exit_with_splash() -> None:
        code = backend.wait_death()
        if code is not None:
            note(f"{backend.ENGINE} est mort en service (code {code})")
            os._exit(1)  # le fil principal est bloque dans la lecture de stdin

    threading.Thread(target=exit_with_splash, daemon=True).start()

    workers: list[threading.Thread] = []
    try:
        for raw_line in stdin:
            if not raw_line.strip():
                continue
            try:
                req = json.loads(raw_line)
            except ValueError:
                note("ligne ignoree (pas du JSON)")
                continue
            if not isinstance(req, dict):
                continue
            cmd = req.get("cmd")
            rid = req.get("id")
            if cmd == "gen" and isinstance(rid, (str, int)):
                thread = threading.Thread(target=backend.stream_chat, args=(req, emit), daemon=True)
                thread.start()
                workers.append(thread)
                workers = [t for t in workers if t.is_alive()]
            elif cmd == "cancel" and isinstance(rid, (str, int)):
                backend.cancel(str(rid))
            elif cmd == "stop":
                break
            else:
                note(f"commande ignoree : {cmd!r}")
    finally:
        backend.stop()
    emit({"event": "bye"})
    return 0


def run(backend: SplashBackend) -> int:
    """Fin commune des runners : protocole sur le descripteur de sortie d'origine, SIGTERM, arret du moteur.

    Le descripteur 1 est reserve au protocole : les prints du moteur et des bibliotheques vont sur stderr.
    """
    protocole = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    signal.signal(signal.SIGTERM, _on_sigterm)
    try:
        return serve(backend, sys.stdin, protocole, sys.stderr)
    except Terminated:
        return 0


def main() -> int:
    model_path = os.environ.get("RUNNER_MODEL", "")
    splash_bin = os.environ.get("RUNNER_SPLASH_BIN", "")
    draft_path = os.environ.get("RUNNER_DRAFT_MODEL", "")
    if not model_path or not Path(model_path).is_dir():
        sys.stderr.write(f"runner_splash: RUNNER_MODEL invalide : {model_path!r}\n")
        return 2
    if not splash_bin or not Path(splash_bin).is_file():
        sys.stderr.write(f"runner_splash: RUNNER_SPLASH_BIN invalide : {splash_bin!r}\n")
        return 2
    try:
        recipe = read_recipe(Path(model_path)) or SplashRecipe()
    except RecipeError as err:
        sys.stderr.write(f"runner_splash: {err}\n")
        return 2
    if recipe.hub_model is None and (not draft_path or not Path(draft_path).is_dir()):
        sys.stderr.write(f"runner_splash: RUNNER_DRAFT_MODEL invalide : {draft_path!r}\n")
        return 2

    model_id = os.environ.get("RUNNER_MODEL_ID") or Path(model_path).name
    cache_dir = os.environ.get("RUNNER_SPLASH_CACHE") or None
    cache_size = os.environ.get("RUNNER_SPLASH_DISK") or DEFAULT_CACHE_SIZE
    try:
        slots = max(1, int(os.environ.get("RUNNER_SLOTS", str(SPLASH_SLOTS))))
    except ValueError:
        slots = SPLASH_SLOTS

    return run(
        SplashBackend(
            splash_bin=splash_bin,
            model_path=model_path,
            model_id=model_id,
            draft_path=draft_path or None,
            cache_dir=cache_dir,
            cache_size=cache_size,
            max_concurrent=slots,
            recipe=recipe,
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
