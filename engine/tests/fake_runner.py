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
"""

import json
import sys
import time


def emit(obj):
    print(json.dumps(obj), flush=True)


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
    emit({"event": "ready", "pid": 1234})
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
