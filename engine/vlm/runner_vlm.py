"""Runner mlx-vlm : meme protocole JSONL que le runner mlx-lm (engine/vendor/runner.py).

Lance par un second Python embarque, qui a mlx-vlm. Le superviseur n'a rien a changer pour le piloter.
Un seul rang. Un drafter speculatif est optionnel. Les images des messages `user` (URI `data:` seulement)
sont passees a mlx-vlm, dans l'ordre ; les images des autres messages sont ignorees.

Environnement :
    RUNNER_MODEL        dossier local du modele (requis)
    RUNNER_DRAFT_MODEL  dossier local du drafter speculatif (optionnel)

Entree (stdin), une ligne JSON par commande :
    {"cmd": "gen", "id": "...", "messages": [...], "tools": [...], "max_tokens": N,
     "temperature": F, "top_p": F, "stop": "..." | [...], "enable_thinking": B, "reasoning_effort": "..."}
    {"cmd": "cancel", "id": "..."}
    {"cmd": "stop"}

Sortie (stdout, une ligne JSON par evenement, rien d'autre) :
    {"event": "ready", ...}
    {"event": "progress", "id": "...", "phase": "prefill", "processed": 0, "total": N}
    {"event": "token", "id": "...", "text": "...", "ntoks": N}
    {"event": "progress", "id": "...", "phase": "decode", "ntoks": N, "prompt_tokens": N}   (texte retenu)
    {"event": "tool_delta", "id": "...", "ntoks": N, "call": {"index": I, "id": "call_...",
     "type": "function", "function": {"name": "...", "arguments": "debut"}}}      (ouverture d'un appel)
    {"event": "tool_delta", "id": "...", "ntoks": N, "call": {"index": I, "function": {"arguments": "suite"}}}
    {"event": "done", "id": "...", "ntoks": N, ..., "finish_reason": "stop" | "length" | "cancelled"}
    `done` porte `tool_calls` (appels complets) et `tool_calls_streamed` : le nombre de ses premiers appels
    deja envoyes en entier par `tool_delta`, que le serveur ne renvoie donc pas.
    {"event": "error", "id": "...", "error": "..."}
    {"event": "bye"}

Les imports mlx-vlm sont faits dans MlxVlmBackend : ce module s'importe avec la seule bibliotheque standard.
"""

import json
import os
import queue
import re
import sys
import threading
import time
import uuid
from pathlib import Path

# Plafond quand le client ne demande pas de max_tokens. Meme repli que le runner mlx-lm sans fenetre
# connue (_generation_budget) : la generation s'arrete a l'EOS, pas a un plafond fixe.
NO_CAP = 2**31 - 1
CHAMPS_STATS = ("prompt_tokens", "generation_tokens", "generation_tps", "finish_reason", "cached_tokens")
# Plafond du cache de tampons libres de MLX. La boucle speculative de mlx-vlm cree a chaque tour des
# tableaux de tailles differentes et ne vide jamais ce cache (la boucle ordinaire le vide) : mesure
# 2026-12-10, Nanbeige4.3 + DFlash2, 10 000 jetons, 10 Go de cache pour 8,8 Go en usage, jusqu'au
# blocage du GPU sur un Mac de 24 Go. Plafonne a 2 Go : meme debit (12,4 contre 11,9 tok/s).
CACHE_MLX_MAX = 2 * 1024**3


def borner_cache_mlx(mx) -> None:
    """Plafonne le cache de tampons de MLX (`mx` : le module mlx.core)."""
    mx.set_cache_limit(CACHE_MLX_MAX)


def serve(backend, stdin, stdout, stderr) -> int:
    """Charge le modele, puis traite les commandes une a une. Rend le code de sortie."""
    debut = time.monotonic()
    try:
        drafter = backend.load()
    except Exception as err:
        _note(stderr, f"demarrage impossible ({type(err).__name__}) : {_une_ligne(err)}")
        return 1
    _emit(
        stdout,
        {
            "event": "ready",
            "rank": 0,
            "size": 1,
            "load_s": round(time.monotonic() - debut, 3),
            "speculative": drafter is not None,
            "mtp": False,
            "drafter": None if drafter is None else {"kind": drafter},
        },
    )
    jobs = _Jobs()
    threading.Thread(target=_lire_commandes, args=(stdin, jobs, stderr), daemon=True).start()
    while True:
        genre, req = jobs.next()
        if genre != "gen":
            _emit(stdout, {"event": "bye"})
            return 0
        _generer(backend, req, stdout, jobs)


class _Jobs:
    """File des `gen`, et etat partage avec le lecteur de stdin : en cours, en attente, annule.

    Le lecteur traite `cancel` tout de suite, pendant qu'une generation tourne.
    """

    def __init__(self):
        self._file = queue.Queue()
        self._verrou = threading.Lock()
        self._attente = set()  # ids de `gen` recus, pas encore demarres
        self._annules = set()  # ids annules avant leur demarrage
        self._en_cours = None  # id de la generation active
        self._annulation = None  # threading.Event de la generation active

    def put(self, item) -> None:
        self._file.put(item)

    def next(self):
        return self._file.get()

    def gen(self, req: dict) -> None:
        with self._verrou:
            self._attente.add(req["id"])
            self._file.put(("gen", req))

    def cancel(self, rid) -> None:
        with self._verrou:
            if rid == self._en_cours:
                self._annulation.set()
            elif rid in self._attente:
                self._annules.add(rid)

    def begin(self, rid) -> threading.Event:
        with self._verrou:
            self._attente.discard(rid)
            annulation = threading.Event()
            if rid in self._annules:
                self._annules.discard(rid)
                annulation.set()
            self._en_cours, self._annulation = rid, annulation
            return annulation

    def end(self) -> None:
        with self._verrou:
            self._en_cours, self._annulation = None, None


def _lire_commandes(stdin, jobs: _Jobs, stderr) -> None:
    """Lit stdin jusqu'a `stop` ou EOF, dans son propre fil : `cancel` doit passer pendant une generation."""
    try:
        for ligne in stdin:
            if not ligne.strip():
                continue
            try:
                req = json.loads(ligne)
            except ValueError:
                _note(stderr, "ligne ignoree (pas du JSON)")
                continue
            if not isinstance(req, dict):
                _note(stderr, "ligne ignoree (pas un objet JSON)")
                continue
            cmd = req.get("cmd")
            rid = req.get("id")
            if cmd in ("gen", "cancel") and not isinstance(rid, (str, int)):
                _note(stderr, f"commande {cmd!r} ignoree (id absent)")
            elif cmd == "gen":
                jobs.gen(req)
            elif cmd == "cancel":
                jobs.cancel(rid)
            elif cmd == "stop":
                jobs.put(("stop", None))
                return
            else:
                _note(stderr, f"commande ignoree : {cmd!r}")
    finally:
        jobs.put(("eof", None))


def _generer(backend, req: dict, stdout, jobs: _Jobs) -> None:
    """Traite un `gen` : des `token`, puis exactement un terminal (`done` ou `error`)."""
    rid = req["id"]
    annulation = jobs.begin(rid)
    try:
        _executer(backend, req, rid, stdout, annulation)
    except Exception as err:
        _emit(stdout, {"event": "error", "id": rid, "error": _une_ligne(err)})
    finally:
        jobs.end()


def _executer(backend, req: dict, rid, stdout, annulation: threading.Event) -> None:
    debut = time.monotonic()
    if annulation.is_set():
        _emit(stdout, _done(rid, 0, 0, 0.0, 0.0, "cancelled"))
        return
    messages, images = _aplatir(req.get("messages"))
    tools = req.get("tools") or None
    template_kwargs = {k: req[k] for k in ("enable_thinking", "reasoning_effort") if req.get(k) is not None}
    prompt = backend.render(messages, tools, template_kwargs, num_images=len(images))
    budget = NO_CAP if req.get("max_tokens") is None else int(req["max_tokens"])
    marqueurs = backend.tool_markers(tools) if tools else None
    coupe = _Coupe(
        _arrets(req.get("stop")),
        marqueurs[0] if marqueurs else None,
        getattr(backend, "is_tool_call", None),
    )
    ouvrir = getattr(backend, "tool_stream", None)
    flux = _FluxOutils(ouvrir(tools)) if marqueurs and ouvrir is not None else None

    # mlx-vlm n'annonce pas l'avancement du preremplissage : on donne la taille du prompt, rien de traite.
    compter = getattr(backend, "count_tokens", None)
    total = compter(prompt) if compter is not None else None
    if total:
        _emit(stdout, {"event": "progress", "id": rid, "phase": "prefill", "processed": 0, "total": total})

    stats: dict = {}
    ntoks = 0
    raison = None
    morceaux = backend.generate(prompt, budget, req.get("temperature"), req.get("top_p"), images=images)
    try:
        for morceau in morceaux:
            if annulation.is_set():
                raison = "cancelled"
                break
            ntoks += 1
            for cle in CHAMPS_STATS:
                if morceau.get(cle) is not None:
                    stats[cle] = morceau[cle]
            brut = morceau.get("text") or ""
            texte = coupe.feed(brut)
            deltas = flux.feed(brut) if flux is not None else []
            if texte:
                _emit(stdout, {"event": "token", "id": rid, "text": texte, "ntoks": ntoks})
            for delta in deltas:
                _emit(stdout, {"event": "tool_delta", "id": rid, "ntoks": ntoks, "call": delta})
            if not texte and not deltas and coupe.retenu:
                # Appel d'outil en cours d'ecriture : rien n'est visible avant la fin. Chaque jeton retenu
                # dit que la generation avance, sinon le client coupe sur son delai d'inactivite.
                _emit(
                    stdout,
                    {
                        "event": "progress",
                        "id": rid,
                        "phase": "decode",
                        "ntoks": ntoks,
                        "prompt_tokens": stats.get("prompt_tokens"),
                    },
                )
            if coupe.stopped:
                raison = "stop"
                break
            if ntoks >= budget:
                raison = stats.get("finish_reason") or "length"
                break
    finally:
        close = getattr(morceaux, "close", None)
        if close is not None:
            close()
    if raison is None and annulation.is_set():
        raison = "cancelled"
    if raison is None:
        raison = stats.get("finish_reason") or ("length" if ntoks >= budget else "stop")

    appels = []
    if marqueurs and raison != "cancelled":
        appels = [_appel(c) for c in backend.parse_tools(coupe.full, tools)]
    diffuses = 0
    if flux is not None:
        diffuses, entier = flux.raccorder(appels)
        if not entier and raison not in ("length", "cancelled"):
            # L'analyse finale refuse un appel deja parti (balise fermante oubliee, valeur mal typee) :
            # ce qui est parti ne se reprend pas, on le termine pour que l'agent voie l'appel et corrige.
            _note(sys.stderr, f"appel diffuse refuse par l'analyse finale : {coupe.full[-2000:]!r}")
            clos = flux.clore()
            if clos is None:
                erreur = "appel d'outil invalide apres sa diffusion"
                _emit(stdout, {"event": "error", "id": rid, "error": erreur})
                return
            fins, appels = clos
            for delta in fins:
                _emit(stdout, {"event": "tool_delta", "id": rid, "ntoks": ntoks, "call": delta})
            diffuses = len(appels)
    # Sans appel, le texte retenu (marqueur compris) part en tokens ; annule, le balisage reste cache.
    if not appels and not (flux and flux.envoyes) and not (raison == "cancelled" and coupe.retenu):
        reste = coupe.reste()
        if reste:
            _emit(stdout, {"event": "token", "id": rid, "text": reste, "ntoks": ntoks})

    duree = time.monotonic() - debut
    ntoks = stats["generation_tokens"] if "generation_tokens" in stats else ntoks
    tps = stats.get("generation_tps") or (ntoks / duree if duree > 0 else 0.0)
    fin = _done(rid, ntoks, int(stats.get("prompt_tokens") or 0), duree, tps, raison)
    fin["cached_tokens"] = int(stats.get("cached_tokens") or 0)
    if appels:
        fin["tool_calls"] = appels
        fin["markup_withheld"] = True
        if diffuses:
            fin["tool_calls_streamed"] = diffuses
    _emit(stdout, fin)


def _done(rid, ntoks: int, prompt_tokens: int, duree: float, tps: float, raison: str) -> dict:
    return {
        "event": "done",
        "id": rid,
        "ntoks": ntoks,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": 0,
        "elapsed_s": round(duree, 3),
        "tps": round(float(tps), 2),
        "finish_reason": raison,
    }


class _Coupe:
    """Decide ce qui peut etre emis au fil de la generation.

    Retient la fin du texte tant qu'elle pourrait devenir une chaine d'arret ou le debut du marqueur
    d'appel d'outil. Au marqueur, tout ce qui suit est retenu : le texte reste dans `full` pour
    l'analyse finale des appels. Une chaine d'arret tronque `full` et termine la generation.

    `est_appel(texte apres le marqueur)` dit si la zone marquee est un appel : True (retenue jusqu'a la
    fin), False (relachee, la recherche reprend apres elle) ou None (pas encore decidable, retenue). Sans
    lui, toute zone marquee est un appel. Il sert aux modeles dont le marqueur ouvre aussi les messages de
    reflexion et de texte (Inkling) : sans lui, toute la reflexion serait retenue puis perdue.
    """

    def __init__(self, arrets: list[str], marqueur: str | None, est_appel=None):
        self.arrets = arrets
        self.marqueur = marqueur
        self.est_appel = est_appel
        self.full = ""
        self.sent = 0  # longueur du texte deja emis
        self.mark = None  # position du marqueur, une fois vu
        self.scan = 0  # la recherche du marqueur part d'ici : apres les zones relachees
        self.confirme = False
        self.stopped = False

    @property
    def retenu(self) -> bool:
        return self.mark is not None

    def feed(self, texte: str) -> str:
        """Ajoute un morceau de texte ; rend ce qui peut etre emis maintenant."""
        self.full += texte
        while self.marqueur and not self.confirme:
            if self.mark is None:
                trouve = self.full.find(self.marqueur, max(self.sent, self.scan))
                if trouve < 0:
                    break
                self.mark = trouve
            suite = self.mark + len(self.marqueur)
            verdict = True if self.est_appel is None else self.est_appel(self.full[suite:])
            if verdict is None:
                break
            if verdict:
                self.confirme = True
            else:
                self.mark, self.scan = None, suite
        arret = min((i for i in (self.full.find(s, self.sent) for s in self.arrets) if i >= 0), default=None)
        if arret is not None:
            self.full = self.full[:arret]
            self.stopped = True
            fin = arret if self.mark is None else min(arret, self.mark)
        elif self.mark is not None:
            fin = self.mark
        else:
            fin = len(self.full) - self._retenue()
        out = self.full[self.sent : fin]
        self.sent = fin
        return out

    def reste(self) -> str:
        """Tout le texte pas encore emis."""
        out = self.full[self.sent :]
        self.sent = len(self.full)
        return out

    def _retenue(self) -> int:
        """Longueur de la fin du texte qui pourrait etre le debut d'un marqueur ou d'une chaine d'arret."""
        room = len(self.full) - self.sent
        best = 0
        for motif in [m for m in (self.marqueur, *self.arrets) if m]:
            for k in range(min(len(motif) - 1, room), best, -1):
                if self.full.endswith(motif[:k]):
                    best = k
                    break
        return best


def _arrets(stop) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list):
        raise ValueError("stop : une chaine ou une liste de chaines attendue")
    return [s for s in stop if isinstance(s, str) and s]


# Types de partie image reconnus : l'URL est dans `image_url` (objet `{"url": ...}` ou chaine).
TYPES_IMAGE = ("image_url", "input_image")


def _aplatir(messages) -> tuple[list[dict], list[str]]:
    """Messages pour le moteur : (messages en texte, URI des images).

    Un contenu en liste de parties garde ses parties texte, concatenees. Les images sont les parties
    `image_url` et `input_image` des messages `user`, dans l'ordre ; une URI qui n'est pas `data:` leve
    ValueError. Les images des autres roles sont ignorees.
    """
    if not isinstance(messages, list):
        raise ValueError("messages : une liste attendue")
    out = []
    images: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("message : un objet attendu")
        if isinstance(msg.get("content"), list):
            parties = [p for p in msg["content"] if isinstance(p, dict)]
            texte = "".join(
                p["text"]
                for p in parties
                if p.get("type", "text") == "text" and isinstance(p.get("text"), str)
            )
            if msg.get("role") == "user":
                for p in parties:
                    if p.get("type") in TYPES_IMAGE:
                        images.append(_uri_image(p))
            msg = {**msg, "content": texte}
        out.append(msg)
    return out, images


def _uri_image(part: dict) -> str:
    """URI `data:` d'une partie image. Toute autre forme leve ValueError : pas de telechargement."""
    ref = part.get("image_url")
    url = ref.get("url") if isinstance(ref, dict) else ref
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("image : seule une URI data: est acceptee")
    return url


# En-tete d'un message dont le genre est annonce (`...<|content_GENRE|>`), appel d'outil ou non.
EN_TETE_MESSAGE = re.compile(r"[^<]*<\|content_\w+\|>")
# Sans en-tete reconnu au bout de cette longueur, la zone marquee n'est pas un appel.
EN_TETE_MAX = 256


def zone_d_appel(charge_utile, texte: str) -> bool | None:
    """La zone qui suit le marqueur est-elle un appel d'outil ? None tant que son en-tete est incomplet.

    `charge_utile(texte)` est le `tool_call_payload` du parseur : le corps de l'appel, ou None.
    """
    if charge_utile(texte) is not None:
        return True
    if EN_TETE_MESSAGE.match(texte) or len(texte) > EN_TETE_MAX:
        return False
    return None


class _FluxOutils:
    """Appels d'outil emis au fil de la generation, par-dessus l'analyseur incremental du parseur.

    `feed` rend les deltas a emettre (forme OpenAI : ouverture avec `id` et `name`, puis fragments
    d'arguments). `raccorder` aligne, a la fin, les appels complets sur ce qui est deja parti.
    """

    def __init__(self, etat):
        self.etat = etat
        self.envoyes: dict[int, dict] = {}  # index -> {"id", "name", "arguments"} deja emis
        self.casse = False

    def feed(self, texte: str) -> list[dict]:
        if self.etat is None or self.casse:
            return []
        try:
            deltas = self.etat.feed(texte)
        except ValueError:
            # L'analyseur refuse la suite d'un appel deja diffuse : `raccorder` rendra None.
            self.casse = True
            return []
        out = []
        for delta in deltas:
            index, fonction = delta["index"], delta.get("function") or {}
            fragment = fonction.get("arguments") or ""
            connu = self.envoyes.get(index)
            if connu is None:
                connu = {"id": "call_" + uuid.uuid4().hex[:12], "name": fonction.get("name"), "arguments": ""}
                self.envoyes[index] = connu
                appel = {
                    "index": index,
                    "id": connu["id"],
                    "type": "function",
                    "function": {"name": connu["name"], "arguments": fragment},
                }
            else:
                appel = {"index": index, "function": {"arguments": fragment}}
            connu["arguments"] += fragment
            out.append(appel)
        return out

    def raccorder(self, appels: list[dict]) -> tuple[int, bool]:
        """Donne aux appels complets l'id et les arguments deja emis. Rend (nombre d'appels entierement
        diffuses, tout est raccorde). Faux : un appel diffuse n'a pas d'appel complet identique, parce
        que la generation a ete coupee en plein appel ou que l'appel s'est revele invalide."""
        faits = 0
        for index in sorted(self.envoyes):
            emis = self.envoyes[index]
            if index >= len(appels):
                return faits, False
            fonction = appels[index]["function"]
            try:
                pareil = fonction["name"] == emis["name"] and json.loads(emis["arguments"]) == json.loads(
                    fonction["arguments"]
                )
            except ValueError:
                pareil = False
            if not pareil:
                return faits, False
            appels[index]["id"] = emis["id"]
            fonction["arguments"] = emis["arguments"]
            faits += 1
        return faits, not self.casse

    def clore(self) -> tuple[list[dict], list[dict]] | None:
        """Les appels tels qu'ils sont partis, termines : rend (deltas de fermeture, appels), ou None si
        des arguments emis ne forment pas un objet JSON, meme fermes d'une accolade."""
        fins, appels = [], []
        for index in sorted(self.envoyes):
            emis = self.envoyes[index]
            fin = next((f for f in ("", "}") if _objet_json(emis["arguments"] + f)), None)
            if fin is None:
                return None
            if fin:
                fins.append({"index": index, "function": {"arguments": fin}})
            appels.append(
                {
                    "id": emis["id"],
                    "type": "function",
                    "function": {"name": emis["name"], "arguments": emis["arguments"] + fin},
                }
            )
        return fins, appels


def _objet_json(texte: str) -> bool:
    try:
        return isinstance(json.loads(texte), dict)
    except ValueError:
        return False


def _appel(appel: dict) -> dict:
    """Forme d'un tool_call du runner mlx-lm : id call_<hex>, arguments en chaine JSON, sans `index`."""
    fonction = appel["function"]
    args = fonction.get("arguments", {})
    return {
        "id": "call_" + uuid.uuid4().hex[:12],
        "type": "function",
        "function": {
            "name": fonction["name"],
            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
        },
    }


def _emit(stdout, event: dict) -> None:
    stdout.write(json.dumps(event) + "\n")
    stdout.flush()


def _note(stderr, message: str) -> None:
    stderr.write(f"runner_vlm: {message}\n")
    stderr.flush()


def _une_ligne(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


class MlxVlmBackend:
    """Moteur mlx-vlm : chargement du modele et du drafter, rendu du prompt, generation.

    Les imports mlx-vlm sont dans les methodes : le module reste importable sans mlx.
    """

    def __init__(self, dossier: str, dossier_brouillon: str | None = None):
        self.dossier = dossier
        self.dossier_brouillon = dossier_brouillon
        self.modele = None
        self.processeur = None
        self.brouillon = None
        self.genre_brouillon = None
        # Cache de prompt garde d'une requete a la suivante : un agent renvoie a chaque etape tout son
        # contexte, dont seule la fin est nouvelle. Sans lui, le prefixe entier est recalcule a chaque fois
        # (62 000 jetons et 100 s par etape sur csh-harness/7).
        self.cache_prompt = None

    def load(self) -> str | None:
        """Charge le modele, puis le drafter si demande. Rend le genre du drafter, ou None."""
        import mlx.core as mx
        from mlx_vlm import load

        borner_cache_mlx(mx)
        from mlx_vlm.speculative import drafters
        from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility

        self.modele, self.processeur = load(self.dossier)
        if self.dossier_brouillon is None:
            return None
        self.brouillon, self.genre_brouillon = load_drafter(self.dossier_brouillon)
        # mlx-vlm range tout model_type inconnu en "dflash" (DEFAULT_DRAFTER_KIND) : un modele ordinaire
        # passerait pour un drafter. On refuse ce que mlx-vlm ne reconnait pas, avec son propre test.
        config = getattr(self.brouillon, "config", None)
        model_type = drafters._cfg_get(config, "model_type") or drafters._cfg_get(
            config, "speculators_model_type"
        )
        if drafters._expected_drafter_kind(model_type, config) is None:
            raise ValueError(f"{self.dossier_brouillon} n'est pas un drafter (model_type={model_type!r})")
        validate_drafter_compatibility(self.modele, self.brouillon, self.genre_brouillon)
        return self.genre_brouillon

    def render(self, messages: list[dict], tools, template_kwargs: dict, num_images: int = 0) -> str:
        from mlx_vlm.prompt_utils import apply_chat_template

        config = getattr(self.modele, "config", None)
        if num_images > 0:
            template_kwargs = {**template_kwargs, "num_images": num_images}
        return apply_chat_template(self.processeur, config, messages, tools=tools, **template_kwargs)

    def count_tokens(self, prompt: str) -> int | None:
        """Nombre de jetons du prompt, compte comme mlx-vlm le tokenise. None si le compte echoue."""
        from mlx_vlm.utils import should_add_special_tokens

        try:
            tokenizer = getattr(self.processeur, "tokenizer", self.processeur)
            speciaux = should_add_special_tokens(self.modele.config.model_type, self.processeur)
            return len(tokenizer.encode(prompt, add_special_tokens=speciaux))
        except Exception:
            return None

    def generate(self, prompt: str, max_tokens: int, temperature, top_p, images=None):
        """Rend les morceaux de la generation : {"text": ...}, et les compteurs sur le dernier.

        `images` : URI `data:` des images du tour, passees a mlx-vlm dans l'ordre (rien si la liste est vide).
        """
        from mlx_vlm.generate import stream_generate

        kwargs = {"max_tokens": max_tokens}
        if images:
            kwargs["image"] = list(images)
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if top_p is not None:
            kwargs["top_p"] = float(top_p)
        if self.brouillon is not None:
            kwargs["draft_model"] = self.brouillon
            kwargs["draft_kind"] = self.genre_brouillon
        from mlx_vlm.generate import PromptCacheState

        if self.cache_prompt is None:
            self.cache_prompt = PromptCacheState()
        etat, self.cache_prompt = self.cache_prompt, None
        kwargs["prompt_cache_state"] = etat
        for resultat in stream_generate(self.modele, self.processeur, prompt, **kwargs):
            yield {
                "text": resultat.text,
                "prompt_tokens": resultat.prompt_tokens,
                "generation_tokens": resultat.generation_tokens,
                "generation_tps": resultat.generation_tps,
                "finish_reason": resultat.finish_reason,
                "cached_tokens": getattr(resultat, "cached_tokens", None),
            }
        # L'etat n'est rendu qu'apres une generation menee a son terme : mlx-vlm modifie le cache en place
        # et n'enregistre les jetons qu'a la fin. Interrompue (annulation, arret, erreur), elle laisse un
        # cache qui ne correspond plus a ses jetons : il est abandonne, la requete suivante repart a froid.
        self.cache_prompt = etat

    def _module_outils(self):
        """Module de parseur d'outils du modele, ou None si le modele n'en a pas."""
        from mlx_vlm.tools.registry import _infer_tool_parser_from_processor, load_tool_module

        nom = _infer_tool_parser_from_processor(self.processeur)
        if not nom:
            return None
        try:
            return load_tool_module(nom)
        except ValueError:
            return None

    def tool_markers(self, tools) -> tuple[str, str] | None:
        module = self._module_outils()
        if module is None:
            return None
        return module.tool_call_start, module.tool_call_end

    def is_tool_call(self, texte: str) -> bool | None:
        """La zone ouverte par le marqueur est-elle un appel ? Voir `zone_d_appel`."""
        charge_utile = getattr(self._module_outils(), "tool_call_payload", None)
        return True if charge_utile is None else zone_d_appel(charge_utile, texte)

    def tool_stream(self, tools):
        """Analyseur incremental des appels du modele (mlx-vlm), ou None s'il n'y en a pas."""
        module = self._module_outils()
        if module is None:
            return None
        try:
            from mlx_vlm.tools.streaming import ToolCallDeltaState
        except ImportError:
            return None
        return ToolCallDeltaState(module, tools)

    def parse_tools(self, text: str, tools) -> list[dict]:
        from mlx_vlm.tools import process_tool_calls

        module = self._module_outils()
        if module is None:
            return []
        return process_tool_calls(text, module, tools).calls


def main() -> int:
    modele = os.environ.get("RUNNER_MODEL", "")
    if not modele:
        sys.stderr.write("runner_vlm: RUNNER_MODEL absent (dossier local du modele requis)\n")
        return 2
    if not Path(modele).is_dir():
        sys.stderr.write(f"runner_vlm: RUNNER_MODEL n'est pas un dossier : {modele}\n")
        return 2
    brouillon = os.environ.get("RUNNER_DRAFT_MODEL") or None
    if brouillon is not None and not Path(brouillon).is_dir():
        sys.stderr.write(f"runner_vlm: RUNNER_DRAFT_MODEL n'est pas un dossier : {brouillon}\n")
        return 2
    # stdout est reserve au protocole : le descripteur 1 part vers stderr, pour qu'aucun print
    # (Python ou bibliotheque C) n'abime le flux JSON.
    protocole = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(MlxVlmBackend(modele, brouillon), sys.stdin, protocole, sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
