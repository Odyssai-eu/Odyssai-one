"""Runner mlx-vlm (engine/vlm/runner_vlm.py) : protocole JSONL, sans mlx ni modele.

`serve` tourne dans un fil, avec un stdin et un stdout de test. Aucun sleep : les attentes sont
des evenements (`wait_for`) ou un compteur de lectures de stdin (`wait_read`).
"""

import io
import json
import queue
import re
import subprocess
import sys
import threading
from pathlib import Path

import pytest
from vlm import runner_vlm

ENGINE = Path(__file__).resolve().parents[1]
TIMEOUT = 5.0
TOOLS = [{"type": "function", "function": {"name": "get", "parameters": {"type": "object"}}}]


class FakeBackend:
    """Faux moteur : sortie scriptee. `gate` bloque avant le 2e morceau, jusqu'au set du test."""

    def __init__(
        self, script=("a", "b", "c"), drafter=None, load_error=None, gate=None, parser=True, fail_next=False
    ):
        self.script = list(script)
        self.drafter = drafter
        self.load_error = load_error
        self.gate = gate
        self.parser = parser
        self.fail_next = fail_next
        self.renders = []
        self.calls = []

    def load(self):
        if self.load_error is not None:
            raise self.load_error
        return self.drafter

    def render(self, messages, tools, template_kwargs, num_images=0):
        self.renders.append((messages, tools, template_kwargs, num_images))
        return "PROMPT"

    def tool_markers(self, tools):
        return ("<tool_call>", "</tool_call>") if self.parser else None

    def parse_tools(self, text, tools):
        # Forme brute, avec `index` : le runner doit la ramener a la forme du runner mlx-lm.
        return [
            {
                "id": "x",
                "type": "function",
                "index": 0,
                "function": {"name": nom, "arguments": json.dumps({"arg": arg})},
            }
            for nom, arg in re.findall(r"<tool_call>(\w+)\((.*?)\)</tool_call>", text)
        ]

    def generate(self, prompt, max_tokens, temperature, top_p, images=None):
        self.calls.append(
            {
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "images": images,
            }
        )
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("moteur en panne")
        textes = self.script[:max_tokens]
        fin = "length" if len(textes) < len(self.script) else "stop"
        for i, texte in enumerate(textes):
            if i == 1 and self.gate is not None:
                self.gate.wait(TIMEOUT)
            morceau = {"text": texte}
            if i == len(textes) - 1:
                morceau.update(
                    prompt_tokens=7, generation_tokens=len(textes), generation_tps=12.5, finish_reason=fin
                )
            yield morceau


class Lines:
    """stdin de test : le test pousse les lignes, et chaque lecture du lecteur est comptee.

    `push` rend le numero de la ligne (1 pour la premiere). Le lecteur ne demande la ligne suivante
    qu'une fois la precedente traitee : `wait_read(k + 1)` garantit donc que la ligne k est traitee.
    """

    def __init__(self):
        self._file = queue.Queue()
        self._cond = threading.Condition()
        self._lues = 0
        self._poussees = 0

    def push(self, obj) -> int:
        self._poussees += 1
        self._file.put(obj if isinstance(obj, str) else json.dumps(obj) + "\n")
        return self._poussees

    def close(self) -> None:
        self._file.put(None)

    def __iter__(self):
        return self

    def __next__(self):
        with self._cond:
            self._lues += 1
            self._cond.notify_all()
        try:
            item = self._file.get(timeout=TIMEOUT)
        except queue.Empty:
            raise StopIteration from None
        if item is None:
            raise StopIteration
        return item

    def wait_read(self, n: int) -> None:
        with self._cond:
            if not self._cond.wait_for(lambda: self._lues >= n, TIMEOUT):
                pytest.fail(f"le lecteur de stdin n'a pas depasse la lecture {n}")


class Out:
    """stdout de test : chaque ligne ecrite est gardee ; `wait_for` attend un evenement precis."""

    def __init__(self):
        self.lines = []
        self._buf = ""
        self._new = queue.Queue()

    def write(self, text: str) -> None:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self.lines.append(line)
            self._new.put(line)

    def flush(self) -> None:
        pass

    def events(self) -> list[dict]:
        return [json.loads(line) for line in self.lines]

    def wait_for(self, predicate) -> dict:
        while True:
            try:
                event = json.loads(self._new.get(timeout=TIMEOUT))
            except queue.Empty:
                pytest.fail("evenement attendu absent")
            if predicate(event):
                return event


class Session:
    """Fait tourner `serve` dans un fil, avec les faux flux."""

    def __init__(self, backend):
        self.lines = Lines()
        self.out = Out()
        self.err = io.StringIO()
        self._rc = None
        self._exc = None
        self._thread = threading.Thread(target=self._run, args=(backend,), daemon=True)
        self._thread.start()

    def _run(self, backend) -> None:
        try:
            self._rc = runner_vlm.serve(backend, self.lines, self.out, self.err)
        except BaseException as exc:  # remonte au test dans join()
            self._exc = exc

    def join(self) -> int:
        self._thread.join(TIMEOUT)
        if self._thread.is_alive():
            pytest.fail("serve ne rend pas la main")
        if self._exc is not None:
            raise self._exc
        return self._rc


@pytest.fixture
def run():
    made = []

    def start(backend=None):
        session = Session(backend if backend is not None else FakeBackend())
        made.append(session)
        return session

    yield start
    for session in made:
        session.lines.close()


def gen(rid, **extra):
    return {"cmd": "gen", "id": rid, "messages": [{"role": "user", "content": "salut"}], **extra}


def kinds(events):
    return [e["event"] for e in events]


def tokens_of(events, rid):
    return [e["text"] for e in events if e["event"] == "token" and e["id"] == rid]


def test_gen_emet_les_tokens_puis_done(run):
    backend = FakeBackend(script=["Bon", "jour"])
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=10, temperature=0.3, top_p=0.9))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()
    assert kinds(evs) == ["ready", "token", "token", "done", "bye"]
    ready = evs[0]
    assert ready["rank"] == 0 and ready["size"] == 1 and ready["load_s"] >= 0
    assert ready["speculative"] is False and ready["drafter"] is None
    assert tokens_of(evs, "r1") == ["Bon", "jour"]
    done = evs[3]
    assert done["id"] == "r1"
    assert done["ntoks"] == 2
    assert done["prompt_tokens"] == 7
    assert done["elapsed_s"] >= 0
    assert done["tps"] == 12.5
    assert done["finish_reason"] == "stop"
    assert "tool_calls" not in done and "markup_withheld" not in done
    assert backend.calls[0] == {
        "prompt": "PROMPT",
        "max_tokens": 10,
        "temperature": 0.3,
        "top_p": 0.9,
        "images": [],
    }


def test_gen_annonce_la_taille_du_prompt_avant_le_premier_jeton(run):
    backend = FakeBackend(script=["Bon", "jour"])
    backend.count_tokens = lambda prompt: 2123 if prompt == "PROMPT" else 0
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=10))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()
    assert kinds(evs) == ["ready", "progress", "token", "token", "done", "bye"]
    assert evs[1] == {"event": "progress", "id": "r1", "phase": "prefill", "processed": 0, "total": 2123}


def test_gen_sans_compte_de_jetons_n_annonce_rien(run):
    backend = FakeBackend(script=["Bon"])
    backend.count_tokens = lambda prompt: None
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=10))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    assert kinds(s.out.events()) == ["ready", "token", "done", "bye"]


def test_max_tokens_atteint_donne_length(run):
    s = run(FakeBackend(script=["a", "b", "c"]))
    s.lines.push(gen("r1", max_tokens=2))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = s.out.events()
    assert tokens_of(evs, "r1") == ["a", "b"]
    done = next(e for e in evs if e["event"] == "done")
    assert done["finish_reason"] == "length" and done["ntoks"] == 2


def test_max_tokens_absent_ne_plafonne_pas(run):
    backend = FakeBackend(script=["a"])
    s = run(backend)
    s.lines.push(gen("r1"))
    s.lines.push({"cmd": "stop"})
    s.join()
    assert backend.calls[0]["max_tokens"] == runner_vlm.NO_CAP


def test_cancel_pendant_une_generation(run):
    gate = threading.Event()
    s = run(FakeBackend(script=["a", "b", "c"], gate=gate))
    s.lines.push(gen("r1"))
    s.out.wait_for(lambda e: e["event"] == "token")  # "a" est emis, la generation attend le gate
    k = s.lines.push({"cmd": "cancel", "id": "r1"})
    s.lines.wait_read(k + 1)  # le cancel est traite
    gate.set()
    s.lines.push(gen("r2"))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()
    assert tokens_of(evs, "r1") == ["a"]
    done1 = next(e for e in evs if e["event"] == "done" and e["id"] == "r1")
    assert done1["finish_reason"] == "cancelled"
    # La generation suivante est servie normalement.
    assert tokens_of(evs, "r2") == ["a", "b", "c"]
    done2 = next(e for e in evs if e["event"] == "done" and e["id"] == "r2")
    assert done2["finish_reason"] == "stop"


def test_cancel_d_une_requete_en_file(run):
    gate = threading.Event()
    backend = FakeBackend(script=["a", "b"], gate=gate)
    s = run(backend)
    s.lines.push(gen("r1"))
    s.out.wait_for(lambda e: e["event"] == "token")
    kb = s.lines.push(gen("r2"))
    s.lines.wait_read(kb + 1)  # r2 est en file
    kc = s.lines.push({"cmd": "cancel", "id": "r2"})
    s.lines.wait_read(kc + 1)  # le cancel est traite avant que r1 ne reprenne
    gate.set()
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()
    done2 = next(e for e in evs if e["event"] == "done" and e["id"] == "r2")
    assert done2["ntoks"] == 0 and done2["finish_reason"] == "cancelled"
    assert tokens_of(evs, "r2") == []
    assert len(backend.calls) == 1  # r2 n'a jamais touche au moteur
    done1 = next(e for e in evs if e["event"] == "done" and e["id"] == "r1")
    assert done1["finish_reason"] == "stop"


def test_stop_au_repos_et_eof_rendent_bye(run):
    s = run()
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    assert kinds(s.out.events()) == ["ready", "bye"]
    s2 = run()
    s2.lines.close()
    assert s2.join() == 0
    assert kinds(s2.out.events()) == ["ready", "bye"]


def test_outils_jamais_emis_meme_marqueur_coupe(run):
    backend = FakeBackend(script=["Voici ", "<tool_", "call>get(x)</tool_call>"])
    s = run(backend)
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = s.out.events()
    texts = tokens_of(evs, "r1")
    assert texts == ["Voici "]
    assert not any("<tool" in t or "call>" in t for t in texts)
    done = next(e for e in evs if e["event"] == "done")
    assert done["markup_withheld"] is True
    assert done["finish_reason"] == "stop"
    calls = done["tool_calls"]
    assert len(calls) == 1
    assert set(calls[0]) == {"id", "type", "function"}
    assert calls[0]["id"].startswith("call_") and calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get"
    assert json.loads(calls[0]["function"]["arguments"]) == {"arg": "x"}


def test_appel_d_outil_retenu_donne_un_progress_par_jeton(run):
    """Un appel long ne laisse pas le flux muet : chaque jeton retenu dit que la generation avance."""
    s = run(FakeBackend(script=["Voici ", "<tool_call>", "get(", "x)", "</tool_call>"]))
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = [e for e in s.out.events() if e.get("id") == "r1"]
    decode = [e for e in evs if e["event"] == "progress" and e["phase"] == "decode"]
    assert [e["ntoks"] for e in decode] == [2, 3, 4, 5]
    assert tokens_of(evs, "r1") == ["Voici "]
    assert evs[-1]["event"] == "done" and len(evs[-1]["tool_calls"]) == 1


def test_outils_sans_appel_tout_le_texte_part(run):
    s = run(FakeBackend(script=["Bonjour", " monde"]))
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = s.out.events()
    assert tokens_of(evs, "r1") == ["Bonjour", " monde"]
    done = next(e for e in evs if e["event"] == "done")
    assert "tool_calls" not in done and "markup_withheld" not in done


def test_sans_parseur_le_marqueur_reste_du_texte(run):
    s = run(FakeBackend(script=["<tool_call>get(x)</tool_call>"], parser=False))
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = s.out.events()
    assert tokens_of(evs, "r1") == ["<tool_call>get(x)</tool_call>"]
    assert "tool_calls" not in next(e for e in evs if e["event"] == "done")


def test_chargement_en_echec_pas_de_ready(run):
    s = run(FakeBackend(load_error=RuntimeError("poids introuvables")))
    assert s.join() == 1
    assert s.out.events() == []
    assert "poids introuvables" in s.err.getvalue()


def test_drafter_annonce_dans_ready(run):
    s = run(FakeBackend(drafter="mtp"))
    s.lines.push({"cmd": "stop"})
    s.join()
    ready = s.out.events()[0]
    assert ready["event"] == "ready"
    assert ready["speculative"] is True
    assert ready["drafter"] == {"kind": "mtp"}
    assert ready["mtp"] is False


def test_erreur_pendant_une_generation_puis_suite(run):
    s = run(FakeBackend(script=["x"], fail_next=True))
    s.lines.push(gen("r1"))
    s.lines.push(gen("r2"))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()
    err = next(e for e in evs if e["event"] == "error")
    assert err["id"] == "r1" and "moteur en panne" in err["error"]
    assert not any(e["event"] == "done" and e["id"] == "r1" for e in evs)
    assert tokens_of(evs, "r2") == ["x"]
    assert next(e for e in evs if e["event"] == "done" and e["id"] == "r2")["finish_reason"] == "stop"


def test_stop_coupe_le_texte_sans_l_emettre(run):
    s = run(FakeBackend(script=["ab", "cSTOPd", "ef"]))
    s.lines.push(gen("r1", stop=["STOP"]))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = s.out.events()
    texts = tokens_of(evs, "r1")
    assert texts == ["ab", "c"]
    assert "STOP" not in "".join(texts) and "d" not in "".join(texts)
    done = next(e for e in evs if e["event"] == "done")
    assert done["finish_reason"] == "stop"


def test_messages_aplatis_et_options_de_modele(run):
    backend = FakeBackend()
    s = run(backend)
    content = [
        {"type": "text", "text": "Bonjour "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "toi"},
    ]
    s.lines.push(
        {
            "cmd": "gen",
            "id": "r1",
            "messages": [{"role": "user", "content": content}],
            "enable_thinking": False,
            "tool_choice": "auto",
            "session_id": "s1",
        }
    )
    s.lines.push({"cmd": "stop"})
    s.join()
    messages, tools, template_kwargs, num_images = backend.renders[0]
    assert messages == [{"role": "user", "content": "Bonjour toi"}]
    assert tools is None
    assert template_kwargs == {"enable_thinking": False}
    assert num_images == 1
    assert backend.calls[0]["images"] == ["data:image/png;base64,AAAA"]


def test_ligne_invalide_et_commande_inconnue_ignorees(run):
    s = run()
    s.lines.push("pas du json\n")
    s.lines.push({"cmd": "inconnu"})
    s.lines.push(gen("r1"))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()  # chaque ligne de stdout doit etre du JSON valide
    assert kinds(evs)[0] == "ready" and kinds(evs)[-1] == "bye"
    assert tokens_of(evs, "r1") == ["a", "b", "c"]
    notes = s.err.getvalue()
    assert "pas du JSON" in notes and "inconnu" in notes
    assert all(line.startswith("{") for line in s.out.lines)


def test_images_user_passees_dans_l_ordre_et_messages_assistant_ignores(run):
    backend = FakeBackend()
    s = run(backend)
    s.lines.push(
        gen(
            "r1",
            messages=[
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,A"}}],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "image_url", "image_url": "data:image/png;base64,Z"}],
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Quelle couleur ?"},
                        {"type": "input_image", "image_url": "data:image/jpeg;base64,B"},
                    ],
                },
            ],
        )
    )
    s.lines.push({"cmd": "stop"})
    s.join()
    messages, _, _, num_images = backend.renders[0]
    assert num_images == 2
    assert messages == [
        {"role": "user", "content": ""},
        {"role": "assistant", "content": ""},
        {"role": "user", "content": "Quelle couleur ?"},
    ]
    assert backend.calls[0]["images"] == ["data:image/png;base64,A", "data:image/jpeg;base64,B"]
    assert kinds(s.out.events())[-2] == "done"


def test_image_http_donne_un_evenement_error(run):
    backend = FakeBackend()
    s = run(backend)
    s.lines.push(
        gen(
            "r1",
            messages=[
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "http://x/a.png"}}]}
            ],
        )
    )
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    evs = s.out.events()
    err = next(e for e in evs if e["event"] == "error")
    assert err["id"] == "r1" and "data:" in err["error"]
    assert backend.renders == [] and backend.calls == []


def test_sans_image_les_appels_restent_ceux_d_avant(run):
    backend = FakeBackend(script=["a"])
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=5))
    s.lines.push({"cmd": "stop"})
    s.join()
    messages, tools, template_kwargs, num_images = backend.renders[0]
    assert messages == [{"role": "user", "content": "salut"}]
    assert (tools, template_kwargs, num_images) == (None, {}, 0)
    assert backend.calls[0]["images"] == []


def test_import_sans_mlx_ni_transformers():
    code = (
        "import sys; from vlm import runner_vlm; "
        "lourds = [k for k in sys.modules if k.split('.')[0] in ('mlx', 'mlx_vlm', 'transformers')]; "
        "print(lourds)"
    )
    res = subprocess.run(
        [sys.executable, "-c", code], cwd=ENGINE, capture_output=True, text=True, timeout=TIMEOUT * 4
    )
    assert res.returncode == 0, res.stderr
    assert res.stdout.strip() == "[]"


# --- appel d'outil au fil de la generation --------------------------------------------------


class FakeStream:
    """Analyseur incremental de test : `<tool_call>nom(valeur)</tool_call>` donne {"arg": "valeur"}."""

    def __init__(self, refuse=False):
        self.texte = ""
        self.sent = None  # arguments deja rendus, None avant l'ouverture de l'appel
        self.refuse = refuse

    def feed(self, texte):
        self.texte += texte
        vu = re.search(r"<tool_call>(\w+)\(([^)]*)(\))?", self.texte)
        if not vu:
            return []
        if self.refuse and vu.group(3):
            raise ValueError("appel invalide")
        arguments = '{"arg": "' + vu.group(2) + ('"}' if vu.group(3) else "")
        if self.sent is None:
            self.sent = arguments
            call = {"index": 0, "id": "u", "type": "function"}
            return [{**call, "function": {"name": vu.group(1), "arguments": arguments}}]
        fragment, self.sent = arguments[len(self.sent) :], arguments
        return [{"index": 0, "function": {"arguments": fragment}}] if fragment else []


class StreamingBackend(FakeBackend):
    """Faux moteur dont le marqueur ouvre aussi des messages qui ne sont pas des appels (Inkling)."""

    def __init__(self, *args, refuse=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.refuse = refuse

    def tool_markers(self, tools):
        return ("<m>", "</m>")

    def is_tool_call(self, texte):
        if texte.startswith("<tool_call>"):
            return True
        return None if "<tool_call>".startswith(texte) else False

    def tool_stream(self, tools):
        return FakeStream(self.refuse)


def run_gen(run, backend):
    s = run(backend)
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    return [e for e in s.out.events() if e.get("id") == "r1"]


def test_la_reflexion_sort_en_flux_et_l_appel_part_par_morceaux(run):
    script = ["<m>pense", "</m>", "<m><tool_", "call>get(", "ab", "cd", ")</tool_call></m>"]
    evs = run_gen(run, StreamingBackend(script=script))
    # Le message qui n'est pas un appel n'est ni retenu ni perdu.
    assert "".join(tokens_of(evs, "r1")) == "<m>pense</m>"
    deltas = [e["call"] for e in evs if e["event"] == "tool_delta"]
    assert deltas[0]["function"]["name"] == "get" and deltas[0]["id"].startswith("call_")
    assert all(set(d) == {"index", "function"} for d in deltas[1:])
    done = evs[-1]
    assert done["event"] == "done" and done["tool_calls_streamed"] == 1
    call = done["tool_calls"][0]
    # Ce qui est parti par morceaux est exactement l'appel final, sous le meme id.
    assert call["id"] == deltas[0]["id"]
    assert "".join(d["function"]["arguments"] for d in deltas) == call["function"]["arguments"]
    assert json.loads(call["function"]["arguments"]) == {"arg": "abcd"}


def test_appel_coupe_par_max_tokens_finit_sans_appel_ni_erreur(run):
    s = run(StreamingBackend(script=["<m><tool_call>get(", "ab", "cd", ")</tool_call></m>"]))
    s.lines.push(gen("r1", tools=TOOLS, max_tokens=2))
    s.lines.push({"cmd": "stop"})
    s.join()
    evs = [e for e in s.out.events() if e.get("id") == "r1"]
    assert any(e["event"] == "tool_delta" for e in evs)
    assert evs[-1]["event"] == "done" and evs[-1]["finish_reason"] == "length"
    assert "tool_calls" not in evs[-1]


def test_appel_invalide_apres_diffusion_est_une_erreur(run):
    evs = run_gen(
        run, StreamingBackend(script=["<m><tool_call>get(", "ab", ")</tool_call></m>"], refuse=True)
    )
    assert evs[-1]["event"] == "error" and "diffusion" in evs[-1]["error"]


class ObjetSansAccolade(FakeStream):
    """Comme qwen3_coder : chaque valeur fermee part, l'accolade finale n'arrive qu'a la fermeture."""

    def feed(self, texte):
        self.texte += texte
        vu = re.search(r"<tool_call>(\w+)\(([^)]*)\)", self.texte)
        if not vu or self.sent is not None:
            return []
        self.sent = '{"arg": "' + vu.group(2) + '"'
        fonction = {"name": vu.group(1), "arguments": self.sent}
        return [{"index": 0, "id": "u", "type": "function", "function": fonction}]


def test_appel_diffuse_refuse_a_la_fin_est_termine(run):
    # Le modele finit sans balise fermante : l'analyse finale ne voit aucun appel, mais il est deja parti.
    backend = StreamingBackend(script=["<m><tool_call>get(", "ab", ")"])
    backend.tool_stream = lambda tools: ObjetSansAccolade()
    evs = run_gen(run, backend)
    deltas = [e["call"] for e in evs if e["event"] == "tool_delta"]
    assert deltas[-1] == {"index": 0, "function": {"arguments": "}"}}
    done = evs[-1]
    assert done["event"] == "done" and done["tool_calls_streamed"] == 1
    call = done["tool_calls"][0]
    assert call["id"] == deltas[0]["id"]
    assert "".join(d["function"]["arguments"] for d in deltas) == call["function"]["arguments"]
    assert json.loads(call["function"]["arguments"]) == {"arg": "ab"}


def test_zone_d_appel_attend_l_en_tete_du_message():
    def charge_utile(texte):
        vu = re.match(r"[^<]*<\|content_invoke_tool_json\|>", texte)
        return texte[vu.end() :] if vu else None

    assert runner_vlm.zone_d_appel(charge_utile, "get<|content_inv") is None
    assert runner_vlm.zone_d_appel(charge_utile, 'get<|content_invoke_tool_json|>{"na') is True
    assert runner_vlm.zone_d_appel(charge_utile, "<|content_thinking|>je pense") is False
    assert runner_vlm.zone_d_appel(charge_utile, "x" * 300) is False


def test_le_cache_de_tampons_mlx_est_plafonne():
    # La boucle speculative de mlx-vlm ne vide jamais ce cache : sans plafond il remplit la memoire du GPU.
    class FauxMx:
        limite = None

        def set_cache_limit(self, octets):
            self.limite = octets

    mx = FauxMx()
    runner_vlm.borner_cache_mlx(mx)
    assert mx.limite == 2 * 1024**3
