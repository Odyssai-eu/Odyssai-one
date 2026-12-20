#!/usr/bin/env python3
"""Faux runner : parle le JSONL du runner pour les tests du superviseur.

Usage: fake_runner.py MODE
  ready      : annonce ready, attend les commandes, répond bye sur stop
  nonjson    : affiche une ligne non JSON avant ready, puis ready
  die        : écrit des lignes sur stderr et sort 1 sans ready
  hang       : n'écrit rien et dort longuement (délai dépassé)
  ignore     : ready, puis ignore stop et continue de dormir
  slowbye    : ready, puis sur stop repond bye et met 0,5 s a sortir (destructeurs)
  lateready  : annonce ready apres 0,3 s
  drafter    : ready, avec "drafter": {"kind": "mtp"} (comme le runner mlx-vlm d'un modele a drafter)
  embed      : ready avec {"kind": "embeddings", "dim": 4} ; chaque gen (champ input, liste de textes)
               rend done avec un vecteur [float(len(texte)), 0.0, 0.0, 1.0] par texte, et
               prompt_tokens = nombre total de mots. Un texte egal a "boom" rend error.
  gen        : ready, puis traite les gen sans les sérialiser (requêtes en parallèle,
               un `overlap` est écrit si un gen arrive pendant un autre). Champs de requête :
               n_tokens (3), delay (0,02 s entre tokens), die_after (sortie après k tokens),
               fail (erreur au lieu de générer ; un objet est fusionné dans l'événement error,
               ex. {"status": 400, "code": ...} pour un refus du moteur), echo_tool_calls (recopié dans done),
               prefill (k : k progress prefill avant les jetons), ntoks porte sur chaque token,
               token_text (texte de chaque token, défaut "t<i>"), token_texts (liste, un texte
               par token : prime sur token_text ; n_tokens vaut alors sa longueur par défaut),
               prompt_tokens (7, recopié
               dans done), echo_request (true : done porte "echo", la commande gen reçue sans
               la clé cmd). Le done d'une génération terminée porte aussi "ntoks" (tokens émis).
               Consignes par session_id : si session_id vaut "test:<json>", les champs du JSON
               sont fusionnés dans la commande gen reçue, avant tout le reste. Permet à un test
               HTTP de piloter le faux runner sans élargir la requête du serveur.
               Chaque commande `cancel` reçue (mode gen) est tracée par
               {"event":"got","cmd":"cancel","id":...}, pour qu'un test voie que l'annulation est arrivée.
"""

import json
import os
import sys
import threading
import time

_out_lock = threading.Lock()


def emit(obj):
    with _out_lock:
        print(json.dumps(obj), flush=True)


def run_job(cmd, flag, jobs, jobs_lock):
    rid = cmd.get("id")

    def finish(event):
        # Retire le job AVANT d'annoncer le terminal : le gen suivant ne doit pas voir un faux overlap.
        with jobs_lock:
            jobs.pop(rid, None)
        emit(event)

    if cmd.get("fail"):
        extra = cmd["fail"] if isinstance(cmd["fail"], dict) else {}
        finish({"event": "error", "id": rid, "error": "boom", **extra})
        return
    texts = cmd.get("token_texts")
    n = cmd.get("n_tokens", len(texts) if texts is not None else 3)
    delay = cmd.get("delay", 0.02)
    die_after = cmd.get("die_after")
    emitted = 0
    # `prefill` : k evenements de preremplissage (processed 1..k sur total k) avant le premier jeton.
    prefill = cmd.get("prefill")
    if prefill:
        for k in range(1, int(prefill) + 1):
            emit({"event": "progress", "id": rid, "phase": "prefill", "processed": k, "total": int(prefill)})
            time.sleep(delay)
    for i in range(n):
        if die_after is not None and emitted >= die_after:
            os._exit(1)
        if flag.is_set():
            finish({"event": "done", "id": rid, "finish_reason": "cancelled"})
            return
        text = texts[i] if texts is not None else cmd.get("token_text", f"t{i}")
        emit({"event": "token", "id": rid, "text": text, "ntoks": emitted + 1})
        emitted += 1
        if i < n - 1:
            time.sleep(delay)
    if die_after is not None and emitted >= die_after:
        os._exit(1)
    if flag.is_set():
        finish({"event": "done", "id": rid, "finish_reason": "cancelled"})
        return
    done = {
        "event": "done",
        "id": rid,
        "finish_reason": "stop",
        "tps": 12.5,
        "ntoks": emitted,
        "prompt_tokens": cmd.get("prompt_tokens", 7),
    }
    if "echo_tool_calls" in cmd:
        done["tool_calls"] = cmd["echo_tool_calls"]
    if cmd.get("echo_request"):
        done["echo"] = {k: v for k, v in cmd.items() if k != "cmd"}
    finish(done)


def apply_test_directives(cmd):
    """Fusionne les consignes de test portées par session_id ("test:<json>") dans la commande gen."""
    sid = cmd.get("session_id")
    if isinstance(sid, str) and sid.startswith("test:"):
        try:
            cmd.update(json.loads(sid[len("test:") :]))
        except ValueError:
            pass  # consigne illisible : la commande part telle quelle
    return cmd


def serve_gen():
    jobs = {}  # id -> threading.Event d'annulation, pour les requetes en cours
    jobs_lock = threading.Lock()
    for line in sys.stdin:
        try:
            cmd = json.loads(line)
        except Exception:
            continue
        kind = cmd.get("cmd")
        if kind == "stop":
            emit({"event": "bye"})
            return
        if kind == "cancel":
            emit({"event": "got", "cmd": "cancel", "id": cmd.get("id")})
            with jobs_lock:
                flag = jobs.get(cmd.get("id"))
            if flag is not None:
                flag.set()
            continue
        if kind == "gen":
            cmd = apply_test_directives(cmd)
            rid = cmd.get("id")
            flag = threading.Event()
            with jobs_lock:
                overlap = bool(jobs)
                jobs[rid] = flag
            emit({"event": "got", "cmd": "gen", "id": rid})
            if overlap:
                emit({"event": "overlap", "id": rid})
            threading.Thread(target=run_job, args=(cmd, flag, jobs, jobs_lock), daemon=True).start()


def serve_embed():
    for line in sys.stdin:
        try:
            cmd = json.loads(line)
        except Exception:
            continue
        kind = cmd.get("cmd")
        if kind == "stop":
            emit({"event": "bye"})
            return
        if kind == "gen":
            textes = cmd.get("input") or []
            rid = cmd.get("id")
            if "boom" in textes:
                emit({"event": "error", "id": rid, "error": "boom"})
                continue
            vecteurs = [[float(len(t)), 0.0, 0.0, 1.0] for t in textes]
            mots = sum(len(t.split()) for t in textes)
            emit({"event": "done", "id": rid, "embeddings": vecteurs, "prompt_tokens": mots})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "ready"
    if mode == "die":
        for i in range(30):
            print(f"faux runner erreur {i}", file=sys.stderr, flush=True)
        sys.exit(1)
    if mode == "hang":
        time.sleep(60)
        return
    if mode == "nonjson":
        print("ligne non JSON qui n'est pas un evenement", flush=True)
    if mode == "lateready":
        time.sleep(0.3)
    ready = {"event": "ready", "pid": 1234}
    if mode == "embed":
        ready = {"event": "ready", "kind": "embeddings", "dim": 4}
    if mode == "drafter":
        ready["drafter"] = {"kind": "mtp"}
    emit(ready)
    if mode == "gen":
        serve_gen()
        return
    if mode == "embed":
        serve_embed()
        return
    if mode == "ignore":
        # Ignore stop : reste vivant jusqu'à ce que le superviseur tue le processus
        while True:
            time.sleep(0.5)
    for line in sys.stdin:
        try:
            cmd = json.loads(line)
        except Exception:
            continue
        if cmd.get("cmd") == "stop":
            emit({"event": "bye"})
            if mode == "slowbye":
                time.sleep(0.5)
            return
        if cmd.get("cmd") == "gen":
            emit({"event": "token", "id": cmd.get("id"), "text": "salut"})
            emit({"event": "done", "id": cmd.get("id"), "finish_reason": "stop"})


if __name__ == "__main__":
    main()
