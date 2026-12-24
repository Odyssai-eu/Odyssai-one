#!/usr/bin/env python3
"""Fake runner: speaks the runner JSONL for supervisor tests.

Usage: fake_runner.py MODE
  ready      : announces ready, waits for commands, replies bye on stop
  nonjson    : prints a non-JSON line before ready, then ready
  die        : writes lines to stderr and exits 1 without ready
  hang       : writes nothing and sleeps for a long time (timeout)
  ignore     : ready, then ignores stop and keeps sleeping
  slowbye    : ready, then on stop replies bye and takes 0.5 s to exit (destructors)
  lateready  : announces ready after 0.3 s
  drafter    : ready, with "drafter": {"kind": "mtp"} (like the mlx-vlm runner of a draft model)
  embed      : ready with {"kind": "embeddings", "dim": 4}; each gen (input field, list of texts)
               returns done with a vector [float(len(text)), 0.0, 0.0, 1.0] per text, and
               prompt_tokens = total number of words. A text equal to "boom" returns error.
  gen        : ready, then handles gen without serializing them (parallel requests,
               an `overlap` is written if a gen arrives during another). Request fields:
               n_tokens (3), delay (0.02 s between tokens), die_after (exit after k tokens),
               fail (error instead of generating; an object is merged into the error event,
               e.g. {"status": 400, "code": ...} for an engine refusal), echo_tool_calls (copied into done),
               prefill (k: k prefill progress before the tokens), ntoks applies to each token,
               token_text (text of each token, default "t<i>"), token_texts (list, one text
               per token: takes precedence over token_text; n_tokens then defaults to its length),
               prompt_tokens (7, copied
               into done), echo_request (true: done carries "echo", the gen command received without
               the cmd key). The done of a completed generation also carries "ntoks" (tokens emitted).
               Per-session_id directives: if session_id is "test:<json>", the JSON fields
               are merged into the gen command received, before everything else. Lets an HTTP test
               drive the fake runner without widening the server request.
               Each `cancel` command received (gen mode) is traced by
               {"event":"got","cmd":"cancel","id":...}, so a test can see that the cancellation arrived.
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
        # Remove the job BEFORE announcing the terminal event: the next gen must not see a fake overlap.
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
    # `prefill`: k prefill events (processed 1..k out of total k) before the first token.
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
    """Merges the test directives carried by session_id ("test:<json>") into the gen command."""
    sid = cmd.get("session_id")
    if isinstance(sid, str) and sid.startswith("test:"):
        try:
            cmd.update(json.loads(sid[len("test:") :]))
        except ValueError:
            pass  # unreadable directive: the command goes out as is
    return cmd


def serve_gen():
    jobs = {}  # id -> threading.Event for cancellation, for in-flight requests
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
            text_list = cmd.get("input") or []
            rid = cmd.get("id")
            if "boom" in text_list:
                emit({"event": "error", "id": rid, "error": "boom"})
                continue
            vectors = [[float(len(t)), 0.0, 0.0, 1.0] for t in text_list]
            words = sum(len(t.split()) for t in text_list)
            emit({"event": "done", "id": rid, "embeddings": vectors, "prompt_tokens": words})


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "ready"
    if mode == "die":
        for i in range(30):
            print(f"fake runner error {i}", file=sys.stderr, flush=True)
        sys.exit(1)
    if mode == "hang":
        time.sleep(60)
        return
    if mode == "nonjson":
        print("non-JSON line that is not an event", flush=True)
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
        # Ignores stop: stays alive until the supervisor kills the process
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
            emit({"event": "token", "id": cmd.get("id"), "text": "hello"})
            emit({"event": "done", "id": cmd.get("id"), "finish_reason": "stop"})


if __name__ == "__main__":
    main()
