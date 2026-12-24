"""mlx-vlm runner: same JSONL protocol as the mlx-lm runner (engine/vendor/runner.py).

Launched by a second embedded Python, which has mlx-vlm. The supervisor has nothing to change to drive it.
Single rank. A speculative drafter is optional. Images from `user` messages (`data:` URIs only)
are passed to mlx-vlm, in order; images from other messages are ignored.

Environment:
    RUNNER_MODEL        local model folder (required)
    RUNNER_DRAFT_MODEL  local speculative drafter folder (optional)

Input (stdin), one JSON line per command:
    {"cmd": "gen", "id": "...", "messages": [...], "tools": [...], "max_tokens": N,
     "temperature": F, "top_p": F, "stop": "..." | [...], "enable_thinking": B, "reasoning_effort": "..."}
    {"cmd": "cancel", "id": "..."}
    {"cmd": "stop"}

Output (stdout, one JSON line per event, nothing else):
    {"event": "ready", ...}
    {"event": "progress", "id": "...", "phase": "prefill", "processed": 0, "total": N}
    {"event": "token", "id": "...", "text": "...", "ntoks": N}
    {"event": "progress", "id": "...", "phase": "decode", "ntoks": N, "prompt_tokens": N}   (retained text)
    {"event": "tool_delta", "id": "...", "ntoks": N, "call": {"index": I, "id": "call_...",
     "type": "function", "function": {"name": "...", "arguments": "start"}}}      (opening of a call)
    {"event": "tool_delta", "id": "...", "ntoks": N, "call": {"index": I, "function": {"arguments": "more"}}}
    {"event": "done", "id": "...", "ntoks": N, ..., "finish_reason": "stop" | "length" | "cancelled"}
    `done` carries `tool_calls` (complete calls) and `tool_calls_streamed`: the number of its first calls
    already sent in full via `tool_delta`, which the server therefore does not resend.
    {"event": "error", "id": "...", "error": "..."}
    {"event": "bye"}

The mlx-vlm imports are done in MlxVlmBackend: this module imports with the standard library only.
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

# Cap when the client does not request max_tokens. Same fallback as the mlx-lm runner with no known window
# (_generation_budget): generation stops at EOS, not at a fixed cap.
NO_CAP = 2**31 - 1
STATS_FIELDS = ("prompt_tokens", "generation_tokens", "generation_tps", "finish_reason", "cached_tokens")
# Cap on MLX's free buffer cache. The mlx-vlm speculative loop creates arrays of
# different sizes on every turn and never clears this cache (the ordinary loop clears it): measured
# 2026-12-10, Nanbeige4.3 + DFlash2, 10,000 tokens, 10 GB of cache for 8.8 GB in use, up to
# GPU lockup on a 24 GB Mac. Capped at 2 GB: same throughput (12.4 vs 11.9 tok/s).
CACHE_MLX_MAX = 2 * 1024**3


def limit_mlx_cache(mx) -> None:
    """Caps MLX's buffer cache (`mx`: the mlx.core module)."""
    mx.set_cache_limit(CACHE_MLX_MAX)


def serve(backend, stdin, stdout, stderr) -> int:
    """Loads the model, then processes commands one by one. Returns the exit code."""
    start_at = time.monotonic()
    try:
        drafter = backend.load()
    except Exception as err:
        _note(stderr, f"startup impossible ({type(err).__name__}): {_one_line(err)}")
        return 1
    _emit(
        stdout,
        {
            "event": "ready",
            "rank": 0,
            "size": 1,
            "load_s": round(time.monotonic() - start_at, 3),
            "speculative": drafter is not None,
            "mtp": False,
            "drafter": None if drafter is None else {"kind": drafter},
        },
    )
    jobs = _Jobs()
    threading.Thread(target=_read_commands, args=(stdin, jobs, stderr), daemon=True).start()
    while True:
        genre, req = jobs.next()
        if genre != "gen":
            _emit(stdout, {"event": "bye"})
            return 0
        _generate(backend, req, stdout, jobs)


class _Jobs:
    """Queue of `gen` jobs, and state shared with the stdin reader: running, pending, cancelled.

    The reader handles `cancel` immediately, while a generation is running.
    """

    def __init__(self):
        self._file = queue.Queue()
        self._mutex = threading.Lock()
        self._wait_delay = set()  # ids of received `gen` jobs, not yet started
        self._cancelled_ids = set()  # ids cancelled before they start
        self._current = None  # id of the active generation
        self._cancellation = None  # threading.Event of the active generation

    def put(self, item) -> None:
        self._file.put(item)

    def next(self):
        return self._file.get()

    def gen(self, req: dict) -> None:
        with self._mutex:
            self._wait_delay.add(req["id"])
            self._file.put(("gen", req))

    def cancel(self, rid) -> None:
        with self._mutex:
            if rid == self._current:
                self._cancellation.set()
            elif rid in self._wait_delay:
                self._cancelled_ids.add(rid)

    def begin(self, rid) -> threading.Event:
        with self._mutex:
            self._wait_delay.discard(rid)
            cancellation = threading.Event()
            if rid in self._cancelled_ids:
                self._cancelled_ids.discard(rid)
                cancellation.set()
            self._current, self._cancellation = rid, cancellation
            return cancellation

    def end(self) -> None:
        with self._mutex:
            self._current, self._cancellation = None, None


def _read_commands(stdin, jobs: _Jobs, stderr) -> None:
    """Reads stdin until `stop` or EOF, in its own thread: `cancel` must get through during a generation."""
    try:
        for line in stdin:
            if not line.strip():
                continue
            try:
                req = json.loads(line)
            except ValueError:
                _note(stderr, "line ignored (not JSON)")
                continue
            if not isinstance(req, dict):
                _note(stderr, "line ignored (not a JSON object)")
                continue
            cmd = req.get("cmd")
            rid = req.get("id")
            if cmd in ("gen", "cancel") and not isinstance(rid, (str, int)):
                _note(stderr, f"command {cmd!r} ignored (id missing)")
            elif cmd == "gen":
                jobs.gen(req)
            elif cmd == "cancel":
                jobs.cancel(rid)
            elif cmd == "stop":
                jobs.put(("stop", None))
                return
            else:
                _note(stderr, f"command ignored: {cmd!r}")
    finally:
        jobs.put(("eof", None))


def _generate(backend, req: dict, stdout, jobs: _Jobs) -> None:
    """Handles a `gen`: some `token`s, then exactly one terminal (`done` or `error`)."""
    rid = req["id"]
    cancellation = jobs.begin(rid)
    try:
        _executer(backend, req, rid, stdout, cancellation)
    except Exception as err:
        _emit(stdout, {"event": "error", "id": rid, "error": _one_line(err)})
    finally:
        jobs.end()


def _executer(backend, req: dict, rid, stdout, cancellation: threading.Event) -> None:
    start_at = time.monotonic()
    if cancellation.is_set():
        _emit(stdout, _done(rid, 0, 0, 0.0, 0.0, "cancelled"))
        return
    messages, images = _flatten(req.get("messages"))
    tools = req.get("tools") or None
    template_kwargs = {k: req[k] for k in ("enable_thinking", "reasoning_effort") if req.get(k) is not None}
    prompt = backend.render(messages, tools, template_kwargs, num_images=len(images))
    budget = NO_CAP if req.get("max_tokens") is None else int(req["max_tokens"])
    markers = backend.tool_markers(tools) if tools else None
    cut_text = _Cut(
        _stops(req.get("stop")),
        markers[0] if markers else None,
        getattr(backend, "is_tool_call", None),
    )
    open_block = getattr(backend, "tool_stream", None)
    flux = _ToolStream(open_block(tools)) if markers and open_block is not None else None

    # mlx-vlm does not report prefill progress: we give the prompt size, nothing processed.
    compter = getattr(backend, "count_tokens", None)
    total = compter(prompt) if compter is not None else None
    if total:
        _emit(stdout, {"event": "progress", "id": rid, "phase": "prefill", "processed": 0, "total": total})

    stats: dict = {}
    ntoks = 0
    reason = None
    pieces = backend.generate(prompt, budget, req.get("temperature"), req.get("top_p"), images=images)
    try:
        for piece in pieces:
            if cancellation.is_set():
                reason = "cancelled"
                break
            ntoks += 1
            for key_name in STATS_FIELDS:
                if piece.get(key_name) is not None:
                    stats[key_name] = piece[key_name]
            brut = piece.get("text") or ""
            text_ = cut_text.feed(brut)
            deltas = flux.feed(brut) if flux is not None else []
            if text_:
                _emit(stdout, {"event": "token", "id": rid, "text": text_, "ntoks": ntoks})
            for delta in deltas:
                _emit(stdout, {"event": "tool_delta", "id": rid, "ntoks": ntoks, "call": delta})
            if not text_ and not deltas and cut_text.held:
                # Tool call being written: nothing is visible until the end. Each held token
                # says generation is progressing, otherwise the client cuts off on its inactivity timeout.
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
            if cut_text.stopped:
                reason = "stop"
                break
            if ntoks >= budget:
                reason = stats.get("finish_reason") or "length"
                break
    finally:
        close = getattr(pieces, "close", None)
        if close is not None:
            close()
    if reason is None and cancellation.is_set():
        reason = "cancelled"
    if reason is None:
        reason = stats.get("finish_reason") or ("length" if ntoks >= budget else "stop")

    found_calls = []
    if markers and reason != "cancelled":
        found_calls = [_call(c) for c in backend.parse_tools(cut_text.full, tools)]
    diffuses = 0
    if flux is not None:
        diffuses, whole = flux.connect(found_calls)
        if not whole and reason not in ("length", "cancelled"):
            # Final analysis rejects an already streamed call (missing closing tag, badly typed value):
            # what has been sent cannot be taken back, so we finish it so the agent sees the call and
            # corrects.
            _note(sys.stderr, f"streamed call rejected by final analysis: {cut_text.full[-2000:]!r}")
            closed = flux.finish()
            if closed is None:
                failure = "invalid tool call after it was streamed"
                _emit(stdout, {"event": "error", "id": rid, "error": failure})
                return
            fins, found_calls = closed
            for delta in fins:
                _emit(stdout, {"event": "tool_delta", "id": rid, "ntoks": ntoks, "call": delta})
            diffuses = len(found_calls)
    # Without a call, the held text (marker included) goes out as tokens; if cancelled, the markup stays
    # hidden.
    if not found_calls and not (flux and flux.already_sent) and not (reason == "cancelled" and cut_text.held):
        reste = cut_text.reste()
        if reste:
            _emit(stdout, {"event": "token", "id": rid, "text": reste, "ntoks": ntoks})

    duration = time.monotonic() - start_at
    ntoks = stats["generation_tokens"] if "generation_tokens" in stats else ntoks
    tps = stats.get("generation_tps") or (ntoks / duration if duration > 0 else 0.0)
    ending = _done(rid, ntoks, int(stats.get("prompt_tokens") or 0), duration, tps, reason)
    ending["cached_tokens"] = int(stats.get("cached_tokens") or 0)
    if found_calls:
        ending["tool_calls"] = found_calls
        ending["markup_withheld"] = True
        if diffuses:
            ending["tool_calls_streamed"] = diffuses
    _emit(stdout, ending)


def _done(rid, ntoks: int, prompt_tokens: int, duration: float, tps: float, reason: str) -> dict:
    return {
        "event": "done",
        "id": rid,
        "ntoks": ntoks,
        "prompt_tokens": prompt_tokens,
        "cached_tokens": 0,
        "elapsed_s": round(duration, 3),
        "tps": round(float(tps), 2),
        "finish_reason": reason,
    }


class _Cut:
    """Decides what can be emitted as generation proceeds.

    Holds back the end of the text while it could become a stop string or the start of the tool call
    marker. At the marker, everything that follows is held back: the text stays in `full` for
    the final call analysis. A stop string truncates `full` and ends generation.

    `est_appel(text after the marker)` says whether the marked zone is a call: True (held back until the
    end), False (released, the search resumes after it) or None (not yet decidable, held back). Without
    it, any marked zone is a call. It is used for models whose marker also opens reasoning and text
    messages (Inkling): without it, all the reasoning would be held back then lost.
    """

    def __init__(self, stop_seqs: list[str], marker: str | None, is_call=None):
        self.stop_seqs = stop_seqs
        self.marker = marker
        self.is_call = is_call
        self.full = ""
        self.sent = 0  # length of the text already emitted
        self.mark = None  # position of the marker, once seen
        self.scan = 0  # the marker search starts here: after the released zones
        self.confirme = False
        self.stopped = False

    @property
    def held(self) -> bool:
        return self.mark is not None

    def feed(self, text_: str) -> str:
        """Adds a piece of text; returns what can be emitted now."""
        self.full += text_
        while self.marker and not self.confirme:
            if self.mark is None:
                found = self.full.find(self.marker, max(self.sent, self.scan))
                if found < 0:
                    break
                self.mark = found
            suite = self.mark + len(self.marker)
            verdict = True if self.is_call is None else self.is_call(self.full[suite:])
            if verdict is None:
                break
            if verdict:
                self.confirme = True
            else:
                self.mark, self.scan = None, suite
        stop_seq = min(
            (i for i in (self.full.find(s, self.sent) for s in self.stop_seqs) if i >= 0), default=None
        )
        if stop_seq is not None:
            self.full = self.full[:stop_seq]
            self.stopped = True
            ending = stop_seq if self.mark is None else min(stop_seq, self.mark)
        elif self.mark is not None:
            ending = self.mark
        else:
            ending = len(self.full) - self._held()
        out = self.full[self.sent : ending]
        self.sent = ending
        return out

    def reste(self) -> str:
        """All the text not yet emitted."""
        out = self.full[self.sent :]
        self.sent = len(self.full)
        return out

    def _held(self) -> int:
        """Length of the end of the text that could be the start of a marker or a stop string."""
        room = len(self.full) - self.sent
        best = 0
        for motif in [m for m in (self.marker, *self.stop_seqs) if m]:
            for k in range(min(len(motif) - 1, room), best, -1):
                if self.full.endswith(motif[:k]):
                    best = k
                    break
        return best


def _stops(stop) -> list[str]:
    if stop is None:
        return []
    if isinstance(stop, str):
        stop = [stop]
    if not isinstance(stop, list):
        raise ValueError("stop: a string or a list of strings expected")
    return [s for s in stop if isinstance(s, str) and s]


# Recognized image part types: the URL is in `image_url` (object `{"url": ...}` or string).
TYPES_IMAGE = ("image_url", "input_image")


def _flatten(messages) -> tuple[list[dict], list[str]]:
    """Messages for the engine: (text messages, image URIs).

    A content given as a list of parts keeps its text parts, concatenated. The images are the
    `image_url` and `input_image` parts of the `user` messages, in order; a URI that is not `data:` raises
    ValueError. Images from other roles are ignored.
    """
    if not isinstance(messages, list):
        raise ValueError("messages: a list expected")
    out = []
    images: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            raise ValueError("message: an object expected")
        if isinstance(msg.get("content"), list):
            parts = [p for p in msg["content"] if isinstance(p, dict)]
            text_ = "".join(
                p["text"] for p in parts if p.get("type", "text") == "text" and isinstance(p.get("text"), str)
            )
            if msg.get("role") == "user":
                for p in parts:
                    if p.get("type") in TYPES_IMAGE:
                        images.append(_uri_image(p))
            msg = {**msg, "content": text_}
        out.append(msg)
    return out, images


def _uri_image(part: dict) -> str:
    """`data:` URI of an image part. Any other form raises ValueError: no download."""
    ref = part.get("image_url")
    url = ref.get("url") if isinstance(ref, dict) else ref
    if not isinstance(url, str) or not url.startswith("data:"):
        raise ValueError("image: only a data: URI is accepted")
    return url


# Header of a message whose kind is announced (`...<|content_KIND|>`), tool call or not.
MESSAGE_HEADER = re.compile(r"[^<]*<\|content_\w+\|>")
# Without a recognized header after this length, the marked zone is not a call.
HEADER_MAX = 256


def call_zone(payload_of, text_: str) -> bool | None:
    """Is the zone following the marker a tool call? None while its header is incomplete.

    `charge_utile(texte)` is the parser's `tool_call_payload`: the call body, or None.
    """
    if payload_of(text_) is not None:
        return True
    if MESSAGE_HEADER.match(text_) or len(text_) > HEADER_MAX:
        return False
    return None


class _ToolStream:
    """Tool calls emitted during generation, on top of the parser's incremental analyzer.

    `feed` returns the deltas to emit (OpenAI shape: opening with `id` and `name`, then argument
    fragments). `connect` aligns, at the end, the complete calls with what has already been sent.
    """

    def __init__(self, state_now):
        self.state_now = state_now
        self.already_sent: dict[int, dict] = {}  # index -> {"id", "name", "arguments"} already emitted
        self.broken = False

    def feed(self, text_: str) -> list[dict]:
        if self.state_now is None or self.broken:
            return []
        try:
            deltas = self.state_now.feed(text_)
        except ValueError:
            # The analyzer rejects the continuation of an already streamed call: `connect` will return None.
            self.broken = True
            return []
        out = []
        for delta in deltas:
            index, function = delta["index"], delta.get("function") or {}
            fragment = function.get("arguments") or ""
            known = self.already_sent.get(index)
            if known is None:
                known = {"id": "call_" + uuid.uuid4().hex[:12], "name": function.get("name"), "arguments": ""}
                self.already_sent[index] = known
                tool_call = {
                    "index": index,
                    "id": known["id"],
                    "type": "function",
                    "function": {"name": known["name"], "arguments": fragment},
                }
            else:
                tool_call = {"index": index, "function": {"arguments": fragment}}
            known["arguments"] += fragment
            out.append(tool_call)
        return out

    def connect(self, found_calls: list[dict]) -> tuple[int, bool]:
        """Gives complete calls the id and arguments already emitted. Returns (number of calls fully
        streamed, everything is aligned). False: a streamed call has no identical complete call, because
        generation was cut mid-call or the call turned out invalid."""
        done_events = 0
        for index in sorted(self.already_sent):
            emitted_text = self.already_sent[index]
            if index >= len(found_calls):
                return done_events, False
            function = found_calls[index]["function"]
            try:
                same = function["name"] == emitted_text["name"] and json.loads(
                    emitted_text["arguments"]
                ) == json.loads(function["arguments"])
            except ValueError:
                same = False
            if not same:
                return done_events, False
            found_calls[index]["id"] = emitted_text["id"]
            function["arguments"] = emitted_text["arguments"]
            done_events += 1
        return done_events, not self.broken

    def finish(self) -> tuple[list[dict], list[dict]] | None:
        """The calls as they were sent, completed: returns (closing deltas, calls), or None if
        emitted arguments do not form a JSON object, even closed with a brace."""
        fins, found_calls = [], []
        for index in sorted(self.already_sent):
            emitted_text = self.already_sent[index]
            ending = next((f for f in ("", "}") if _parse_object(emitted_text["arguments"] + f)), None)
            if ending is None:
                return None
            if ending:
                fins.append({"index": index, "function": {"arguments": ending}})
            found_calls.append(
                {
                    "id": emitted_text["id"],
                    "type": "function",
                    "function": {
                        "name": emitted_text["name"],
                        "arguments": emitted_text["arguments"] + ending,
                    },
                }
            )
        return fins, found_calls


def _parse_object(text_: str) -> bool:
    try:
        return isinstance(json.loads(text_), dict)
    except ValueError:
        return False


def _call(tool_call: dict) -> dict:
    """Shape of a tool_call from the mlx-lm runner: id call_<hex>, arguments as a JSON string, no `index`."""
    function = tool_call["function"]
    args = function.get("arguments", {})
    return {
        "id": "call_" + uuid.uuid4().hex[:12],
        "type": "function",
        "function": {
            "name": function["name"],
            "arguments": args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
        },
    }


def _emit(stdout, event: dict) -> None:
    stdout.write(json.dumps(event) + "\n")
    stdout.flush()


def _note(stderr, message: str) -> None:
    stderr.write(f"runner_vlm: {message}\n")
    stderr.flush()


def _one_line(err: Exception) -> str:
    return " ".join(str(err).split()) or type(err).__name__


class MlxVlmBackend:
    """mlx-vlm engine: loading the model and the drafter, prompt rendering, generation.

    The mlx-vlm imports are inside the methods: the module stays importable without mlx.
    """

    def __init__(self, folder: str, draft_folder: str | None = None):
        self.folder = folder
        self.draft_folder = draft_folder
        self.model_ref = None
        self.processor = None
        self.draft = None
        self.draft_kind = None
        # Prompt cache kept from one request to the next: an agent resends its whole
        # context at each step, of which only the end is new. Without it, the entire prefix is recomputed
        # each time (62,000 tokens and 100 s per step on csh-harness/7).
        self.cache_prompt = None

    def load(self) -> str | None:
        """Loads the model, then the drafter if requested. Returns the drafter kind, or None."""
        import mlx.core as mx
        from mlx_vlm import load

        limit_mlx_cache(mx)
        from mlx_vlm.speculative import drafters
        from mlx_vlm.speculative.drafters import load_drafter, validate_drafter_compatibility

        self.model_ref, self.processor = load(self.folder)
        if self.draft_folder is None:
            return None
        self.draft, self.draft_kind = load_drafter(self.draft_folder)
        # mlx-vlm files any unknown model_type under "dflash" (DEFAULT_DRAFTER_KIND): an ordinary model
        # would pass for a drafter. We reject what mlx-vlm does not recognize, using its own test.
        config = getattr(self.draft, "config", None)
        model_type = drafters._cfg_get(config, "model_type") or drafters._cfg_get(
            config, "speculators_model_type"
        )
        if drafters._expected_drafter_kind(model_type, config) is None:
            raise ValueError(f"{self.draft_folder} is not a drafter (model_type={model_type!r})")
        validate_drafter_compatibility(self.model_ref, self.draft, self.draft_kind)
        return self.draft_kind

    def render(self, messages: list[dict], tools, template_kwargs: dict, num_images: int = 0) -> str:
        from mlx_vlm.prompt_utils import apply_chat_template

        config = getattr(self.model_ref, "config", None)
        if num_images > 0:
            template_kwargs = {**template_kwargs, "num_images": num_images}
        return apply_chat_template(self.processor, config, messages, tools=tools, **template_kwargs)

    def count_tokens(self, prompt: str) -> int | None:
        """Number of tokens in the prompt, counted as mlx-vlm tokenizes it. None if the count fails."""
        from mlx_vlm.utils import should_add_special_tokens

        try:
            tokenizer = getattr(self.processor, "tokenizer", self.processor)
            specials = should_add_special_tokens(self.model_ref.config.model_type, self.processor)
            return len(tokenizer.encode(prompt, add_special_tokens=specials))
        except Exception:
            return None

    def generate(self, prompt: str, max_tokens: int, temperature, top_p, images=None):
        """Yields the generation chunks: {"text": ...}, and the counters on the last one.

        `images`: `data:` URIs of the turn's images, passed to mlx-vlm in order (nothing if the list is
        empty).
        """
        from mlx_vlm.generate import stream_generate

        kwargs = {"max_tokens": max_tokens}
        if images:
            kwargs["image"] = list(images)
        if temperature is not None:
            kwargs["temperature"] = float(temperature)
        if top_p is not None:
            kwargs["top_p"] = float(top_p)
        if self.draft is not None:
            kwargs["draft_model"] = self.draft
            kwargs["draft_kind"] = self.draft_kind
        from mlx_vlm.generate import PromptCacheState

        if self.cache_prompt is None:
            self.cache_prompt = PromptCacheState()
        state_now, self.cache_prompt = self.cache_prompt, None
        kwargs["prompt_cache_state"] = state_now
        for result in stream_generate(self.model_ref, self.processor, prompt, **kwargs):
            yield {
                "text": result.text,
                "prompt_tokens": result.prompt_tokens,
                "generation_tokens": result.generation_tokens,
                "generation_tps": result.generation_tps,
                "finish_reason": result.finish_reason,
                "cached_tokens": getattr(result, "cached_tokens", None),
            }
        # The state is only returned after a generation runs to completion: mlx-vlm modifies the cache in
        # place
        # and only records the tokens at the end. If interrupted (cancellation, stop, error), it leaves a
        # cache that no longer matches its tokens: it is discarded, the next request starts cold.
        self.cache_prompt = state_now

    def _tool_module(self):
        """The model's tool parser module, or None if the model has none."""
        from mlx_vlm.tools.registry import _infer_tool_parser_from_processor, load_tool_module

        name_ = _infer_tool_parser_from_processor(self.processor)
        if not name_:
            return None
        try:
            return load_tool_module(name_)
        except ValueError:
            return None

    def tool_markers(self, tools) -> tuple[str, str] | None:
        module = self._tool_module()
        if module is None:
            return None
        return module.tool_call_start, module.tool_call_end

    def is_tool_call(self, text_: str) -> bool | None:
        """Is the zone opened by the marker a call? See `call_zone`."""
        payload_of = getattr(self._tool_module(), "tool_call_payload", None)
        return True if payload_of is None else call_zone(payload_of, text_)

    def tool_stream(self, tools):
        """Incremental parser for the model's calls (mlx-vlm), or None if there is none."""
        module = self._tool_module()
        if module is None:
            return None
        try:
            from mlx_vlm.tools.streaming import ToolCallDeltaState
        except ImportError:
            return None
        return ToolCallDeltaState(module, tools)

    def parse_tools(self, text: str, tools) -> list[dict]:
        from mlx_vlm.tools import process_tool_calls

        module = self._tool_module()
        if module is None:
            return []
        return process_tool_calls(text, module, tools).calls


def main() -> int:
    model_ref = os.environ.get("RUNNER_MODEL", "")
    if not model_ref:
        sys.stderr.write("runner_vlm: RUNNER_MODEL missing (local model folder required)\n")
        return 2
    if not Path(model_ref).is_dir():
        sys.stderr.write(f"runner_vlm: RUNNER_MODEL is not a folder: {model_ref}\n")
        return 2
    draft = os.environ.get("RUNNER_DRAFT_MODEL") or None
    if draft is not None and not Path(draft).is_dir():
        sys.stderr.write(f"runner_vlm: RUNNER_DRAFT_MODEL is not a folder: {draft}\n")
        return 2
    # stdout is reserved for the protocol: file descriptor 1 goes to stderr, so that no print
    # (Python or C library) corrupts the JSON stream.
    protocole = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return serve(MlxVlmBackend(model_ref, draft), sys.stdin, protocole, sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
