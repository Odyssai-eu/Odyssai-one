"""mlx-vlm runner (engine/vlm/runner_vlm.py): JSONL protocol, without mlx or model.

`serve` runs in a thread, with a test stdin and stdout. No sleep: waits are
events (`wait_for`) or a stdin read counter (`wait_read`).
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
    """Fake engine: scripted output. `gate` blocks before the 2nd chunk, until the test sets it."""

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
        # Raw form, with `index`: the runner must bring it back to the mlx-lm runner form.
        return [
            {
                "id": "x",
                "type": "function",
                "index": 0,
                "function": {"name": name_, "arguments": json.dumps({"arg": arg})},
            }
            for name_, arg in re.findall(r"<tool_call>(\w+)\((.*?)\)</tool_call>", text)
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
            raise RuntimeError("engine down")
        text_list = self.script[:max_tokens]
        ending = "length" if len(text_list) < len(self.script) else "stop"
        for i, text_ in enumerate(text_list):
            if i == 1 and self.gate is not None:
                self.gate.wait(TIMEOUT)
            piece = {"text": text_}
            if i == len(text_list) - 1:
                piece.update(
                    prompt_tokens=7,
                    generation_tokens=len(text_list),
                    generation_tps=12.5,
                    finish_reason=ending,
                )
            yield piece


class Lines:
    """Test stdin: the test pushes lines, and each read by the reader is counted.

    `push` returns the line number (1 for the first). The reader only asks for the next line
    once the previous one is processed: `wait_read(k + 1)` therefore guarantees line k is processed.
    """

    def __init__(self):
        self._file = queue.Queue()
        self._cond = threading.Condition()
        self._lues = 0
        self._pushed = 0

    def push(self, obj) -> int:
        self._pushed += 1
        self._file.put(obj if isinstance(obj, str) else json.dumps(obj) + "\n")
        return self._pushed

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
                pytest.fail(f"the stdin reader did not get past read {n}")


class Out:
    """test stdout: every written line is kept; `wait_for` waits for a specific event."""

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
                pytest.fail("expected event missing")
            if predicate(event):
                return event


class Session:
    """Runs `serve` in a thread, with the fake streams."""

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
        except BaseException as exc:  # propagates to the test in join()
            self._exc = exc

    def join(self) -> int:
        self._thread.join(TIMEOUT)
        if self._thread.is_alive():
            pytest.fail("serve does not return")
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
    return {"cmd": "gen", "id": rid, "messages": [{"role": "user", "content": "hello"}], **extra}


def kinds(events):
    return [e["event"] for e in events]


def tokens_of(events, rid):
    return [e["text"] for e in events if e["event"] == "token" and e["id"] == rid]


def test_gen_emits_the_tokens_then_done(run):
    backend = FakeBackend(script=["Hel", "lo"])
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=10, temperature=0.3, top_p=0.9))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    event_list = s.out.events()
    assert kinds(event_list) == ["ready", "token", "token", "done", "bye"]
    ready = event_list[0]
    assert ready["rank"] == 0 and ready["size"] == 1 and ready["load_s"] >= 0
    assert ready["speculative"] is False and ready["drafter"] is None
    assert tokens_of(event_list, "r1") == ["Hel", "lo"]
    done = event_list[3]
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


def test_gen_announces_the_prompt_size_before_the_first_token(run):
    backend = FakeBackend(script=["Hel", "lo"])
    backend.count_tokens = lambda prompt: 2123 if prompt == "PROMPT" else 0
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=10))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    event_list = s.out.events()
    assert kinds(event_list) == ["ready", "progress", "token", "token", "done", "bye"]
    assert event_list[1] == {
        "event": "progress",
        "id": "r1",
        "phase": "prefill",
        "processed": 0,
        "total": 2123,
    }


def test_gen_without_token_count_announces_nothing(run):
    backend = FakeBackend(script=["Hel"])
    backend.count_tokens = lambda prompt: None
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=10))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    assert kinds(s.out.events()) == ["ready", "token", "done", "bye"]


def test_reaching_max_tokens_gives_length(run):
    s = run(FakeBackend(script=["a", "b", "c"]))
    s.lines.push(gen("r1", max_tokens=2))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = s.out.events()
    assert tokens_of(event_list, "r1") == ["a", "b"]
    done = next(e for e in event_list if e["event"] == "done")
    assert done["finish_reason"] == "length" and done["ntoks"] == 2


def test_missing_max_tokens_sets_no_cap(run):
    backend = FakeBackend(script=["a"])
    s = run(backend)
    s.lines.push(gen("r1"))
    s.lines.push({"cmd": "stop"})
    s.join()
    assert backend.calls[0]["max_tokens"] == runner_vlm.NO_CAP


def test_cancel_during_a_generation(run):
    gate = threading.Event()
    s = run(FakeBackend(script=["a", "b", "c"], gate=gate))
    s.lines.push(gen("r1"))
    s.out.wait_for(lambda e: e["event"] == "token")  # "a" is emitted, generation waits on the gate
    k = s.lines.push({"cmd": "cancel", "id": "r1"})
    s.lines.wait_read(k + 1)  # the cancel is processed
    gate.set()
    s.lines.push(gen("r2"))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    event_list = s.out.events()
    assert tokens_of(event_list, "r1") == ["a"]
    done1 = next(e for e in event_list if e["event"] == "done" and e["id"] == "r1")
    assert done1["finish_reason"] == "cancelled"
    # The following generation is served normally.
    assert tokens_of(event_list, "r2") == ["a", "b", "c"]
    done2 = next(e for e in event_list if e["event"] == "done" and e["id"] == "r2")
    assert done2["finish_reason"] == "stop"


def test_cancel_of_a_queued_request(run):
    gate = threading.Event()
    backend = FakeBackend(script=["a", "b"], gate=gate)
    s = run(backend)
    s.lines.push(gen("r1"))
    s.out.wait_for(lambda e: e["event"] == "token")
    kb = s.lines.push(gen("r2"))
    s.lines.wait_read(kb + 1)  # r2 is queued
    kc = s.lines.push({"cmd": "cancel", "id": "r2"})
    s.lines.wait_read(kc + 1)  # the cancel is processed before r1 resumes
    gate.set()
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    event_list = s.out.events()
    done2 = next(e for e in event_list if e["event"] == "done" and e["id"] == "r2")
    assert done2["ntoks"] == 0 and done2["finish_reason"] == "cancelled"
    assert tokens_of(event_list, "r2") == []
    assert len(backend.calls) == 1  # r2 never touched the engine
    done1 = next(e for e in event_list if e["event"] == "done" and e["id"] == "r1")
    assert done1["finish_reason"] == "stop"


def test_stop_at_rest_and_eof_give_bye(run):
    s = run()
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    assert kinds(s.out.events()) == ["ready", "bye"]
    s2 = run()
    s2.lines.close()
    assert s2.join() == 0
    assert kinds(s2.out.events()) == ["ready", "bye"]


def test_tool_markup_never_emitted_even_with_a_split_marker(run):
    backend = FakeBackend(script=["Here is ", "<tool_", "call>get(x)</tool_call>"])
    s = run(backend)
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = s.out.events()
    texts = tokens_of(event_list, "r1")
    assert texts == ["Here is "]
    assert not any("<tool" in t or "call>" in t for t in texts)
    done = next(e for e in event_list if e["event"] == "done")
    assert done["markup_withheld"] is True
    assert done["finish_reason"] == "stop"
    calls = done["tool_calls"]
    assert len(calls) == 1
    assert set(calls[0]) == {"id", "type", "function"}
    assert calls[0]["id"].startswith("call_") and calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get"
    assert json.loads(calls[0]["function"]["arguments"]) == {"arg": "x"}


def test_a_held_tool_call_gives_one_progress_per_token(run):
    """A long call does not leave the stream silent: each withheld token says the generation is
    progressing."""
    s = run(FakeBackend(script=["Here is ", "<tool_call>", "get(", "x)", "</tool_call>"]))
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = [e for e in s.out.events() if e.get("id") == "r1"]
    decode = [e for e in event_list if e["event"] == "progress" and e["phase"] == "decode"]
    assert [e["ntoks"] for e in decode] == [2, 3, 4, 5]
    assert tokens_of(event_list, "r1") == ["Here is "]
    assert event_list[-1]["event"] == "done" and len(event_list[-1]["tool_calls"]) == 1


def test_tools_without_a_call_send_all_the_text(run):
    s = run(FakeBackend(script=["Hello", " world"]))
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = s.out.events()
    assert tokens_of(event_list, "r1") == ["Hello", " world"]
    done = next(e for e in event_list if e["event"] == "done")
    assert "tool_calls" not in done and "markup_withheld" not in done


def test_without_parser_the_marker_stays_text(run):
    s = run(FakeBackend(script=["<tool_call>get(x)</tool_call>"], parser=False))
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = s.out.events()
    assert tokens_of(event_list, "r1") == ["<tool_call>get(x)</tool_call>"]
    assert "tool_calls" not in next(e for e in event_list if e["event"] == "done")


def test_failed_load_gives_no_ready(run):
    s = run(FakeBackend(load_error=RuntimeError("weights not found")))
    assert s.join() == 1
    assert s.out.events() == []
    assert "weights not found" in s.err.getvalue()


def test_drafter_announced_in_ready(run):
    s = run(FakeBackend(drafter="mtp"))
    s.lines.push({"cmd": "stop"})
    s.join()
    ready = s.out.events()[0]
    assert ready["event"] == "ready"
    assert ready["speculative"] is True
    assert ready["drafter"] == {"kind": "mtp"}
    assert ready["mtp"] is False


def test_error_during_a_generation_then_the_next_one_runs(run):
    s = run(FakeBackend(script=["x"], fail_next=True))
    s.lines.push(gen("r1"))
    s.lines.push(gen("r2"))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    event_list = s.out.events()
    err = next(e for e in event_list if e["event"] == "error")
    assert err["id"] == "r1" and "engine down" in err["error"]
    assert not any(e["event"] == "done" and e["id"] == "r1" for e in event_list)
    assert tokens_of(event_list, "r2") == ["x"]
    assert next(e for e in event_list if e["event"] == "done" and e["id"] == "r2")["finish_reason"] == "stop"


def test_stop_cuts_the_text_without_emitting_it(run):
    s = run(FakeBackend(script=["ab", "cSTOPd", "ef"]))
    s.lines.push(gen("r1", stop=["STOP"]))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = s.out.events()
    texts = tokens_of(event_list, "r1")
    assert texts == ["ab", "c"]
    assert "STOP" not in "".join(texts) and "d" not in "".join(texts)
    done = next(e for e in event_list if e["event"] == "done")
    assert done["finish_reason"] == "stop"


def test_flattened_messages_and_model_options(run):
    backend = FakeBackend()
    s = run(backend)
    content = [
        {"type": "text", "text": "Hello "},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
        {"type": "text", "text": "you"},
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
    assert messages == [{"role": "user", "content": "Hello you"}]
    assert tools is None
    assert template_kwargs == {"enable_thinking": False}
    assert num_images == 1
    assert backend.calls[0]["images"] == ["data:image/png;base64,AAAA"]


def test_invalid_line_and_unknown_command_ignored(run):
    s = run()
    s.lines.push("not json\n")
    s.lines.push({"cmd": "inconnu"})
    s.lines.push(gen("r1"))
    s.lines.push({"cmd": "stop"})
    assert s.join() == 0
    event_list = s.out.events()  # every stdout line must be valid JSON
    assert kinds(event_list)[0] == "ready" and kinds(event_list)[-1] == "bye"
    assert tokens_of(event_list, "r1") == ["a", "b", "c"]
    notes = s.err.getvalue()
    assert "not JSON" in notes and "inconnu" in notes
    assert all(line.startswith("{") for line in s.out.lines)


def test_user_images_passed_in_order_and_assistant_messages_ignored(run):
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
                        {"type": "text", "text": "What color?"},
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
        {"role": "user", "content": "What color?"},
    ]
    assert backend.calls[0]["images"] == ["data:image/png;base64,A", "data:image/jpeg;base64,B"]
    assert kinds(s.out.events())[-2] == "done"


def test_http_image_gives_an_error_event(run):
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
    event_list = s.out.events()
    err = next(e for e in event_list if e["event"] == "error")
    assert err["id"] == "r1" and "data:" in err["error"]
    assert backend.renders == [] and backend.calls == []


def test_without_image_the_calls_are_unchanged(run):
    backend = FakeBackend(script=["a"])
    s = run(backend)
    s.lines.push(gen("r1", max_tokens=5))
    s.lines.push({"cmd": "stop"})
    s.join()
    messages, tools, template_kwargs, num_images = backend.renders[0]
    assert messages == [{"role": "user", "content": "hello"}]
    assert (tools, template_kwargs, num_images) == (None, {}, 0)
    assert backend.calls[0]["images"] == []


def test_import_without_mlx_or_transformers():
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


# --- tool call during generation --------------------------------------------------


class FakeStream:
    """Analyseur incremental de test : `<tool_call>nom(valeur)</tool_call>` donne {"arg": "valeur"}."""

    def __init__(self, refuse=False):
        self.text_ = ""
        self.sent = None  # arguments already emitted, None before the call opens
        self.refuse = refuse

    def feed(self, text_):
        self.text_ += text_
        vu = re.search(r"<tool_call>(\w+)\(([^)]*)(\))?", self.text_)
        if not vu:
            return []
        if self.refuse and vu.group(3):
            raise ValueError("invalid call")
        arguments = '{"arg": "' + vu.group(2) + ('"}' if vu.group(3) else "")
        if self.sent is None:
            self.sent = arguments
            call = {"index": 0, "id": "u", "type": "function"}
            return [{**call, "function": {"name": vu.group(1), "arguments": arguments}}]
        fragment, self.sent = arguments[len(self.sent) :], arguments
        return [{"index": 0, "function": {"arguments": fragment}}] if fragment else []


class StreamingBackend(FakeBackend):
    """Fake engine whose marker also opens messages that are not calls (Inkling)."""

    def __init__(self, *args, refuse=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.refuse = refuse

    def tool_markers(self, tools):
        return ("<m>", "</m>")

    def is_tool_call(self, text_):
        if text_.startswith("<tool_call>"):
            return True
        return None if "<tool_call>".startswith(text_) else False

    def tool_stream(self, tools):
        return FakeStream(self.refuse)


def run_gen(run, backend):
    s = run(backend)
    s.lines.push(gen("r1", tools=TOOLS))
    s.lines.push({"cmd": "stop"})
    s.join()
    return [e for e in s.out.events() if e.get("id") == "r1"]


def test_reasoning_is_streamed_and_the_call_goes_out_in_pieces(run):
    script = ["<m>pense", "</m>", "<m><tool_", "call>get(", "ab", "cd", ")</tool_call></m>"]
    event_list = run_gen(run, StreamingBackend(script=script))
    # The message that is not a call is neither held back nor lost.
    assert "".join(tokens_of(event_list, "r1")) == "<m>pense</m>"
    deltas = [e["call"] for e in event_list if e["event"] == "tool_delta"]
    assert deltas[0]["function"]["name"] == "get" and deltas[0]["id"].startswith("call_")
    assert all(set(d) == {"index", "function"} for d in deltas[1:])
    done = event_list[-1]
    assert done["event"] == "done" and done["tool_calls_streamed"] == 1
    call = done["tool_calls"][0]
    # What went out in pieces is exactly the final call, under the same id.
    assert call["id"] == deltas[0]["id"]
    assert "".join(d["function"]["arguments"] for d in deltas) == call["function"]["arguments"]
    assert json.loads(call["function"]["arguments"]) == {"arg": "abcd"}


def test_call_cut_by_max_tokens_ends_without_call_or_error(run):
    s = run(StreamingBackend(script=["<m><tool_call>get(", "ab", "cd", ")</tool_call></m>"]))
    s.lines.push(gen("r1", tools=TOOLS, max_tokens=2))
    s.lines.push({"cmd": "stop"})
    s.join()
    event_list = [e for e in s.out.events() if e.get("id") == "r1"]
    assert any(e["event"] == "tool_delta" for e in event_list)
    assert event_list[-1]["event"] == "done" and event_list[-1]["finish_reason"] == "length"
    assert "tool_calls" not in event_list[-1]


def test_an_invalid_call_after_streaming_is_an_error(run):
    event_list = run_gen(
        run, StreamingBackend(script=["<m><tool_call>get(", "ab", ")</tool_call></m>"], refuse=True)
    )
    assert event_list[-1]["event"] == "error" and "streamed" in event_list[-1]["error"]


class ObjectWithoutBrace(FakeStream):
    """Like qwen3_coder: each closed value goes out, the final brace only arrives at close."""

    def feed(self, text_):
        self.text_ += text_
        vu = re.search(r"<tool_call>(\w+)\(([^)]*)\)", self.text_)
        if not vu or self.sent is not None:
            return []
        self.sent = '{"arg": "' + vu.group(2) + '"'
        function = {"name": vu.group(1), "arguments": self.sent}
        return [{"index": 0, "id": "u", "type": "function", "function": function}]


def test_a_streamed_call_refused_at_the_end_is_closed(run):
    # The model finishes without a closing tag: the final parse sees no call, but it has already gone out.
    backend = StreamingBackend(script=["<m><tool_call>get(", "ab", ")"])
    backend.tool_stream = lambda tools: ObjectWithoutBrace()
    event_list = run_gen(run, backend)
    deltas = [e["call"] for e in event_list if e["event"] == "tool_delta"]
    assert deltas[-1] == {"index": 0, "function": {"arguments": "}"}}
    done = event_list[-1]
    assert done["event"] == "done" and done["tool_calls_streamed"] == 1
    call = done["tool_calls"][0]
    assert call["id"] == deltas[0]["id"]
    assert "".join(d["function"]["arguments"] for d in deltas) == call["function"]["arguments"]
    assert json.loads(call["function"]["arguments"]) == {"arg": "ab"}


def test_call_zone_waits_for_the_message_header():
    def payload_of(text_):
        vu = re.match(r"[^<]*<\|content_invoke_tool_json\|>", text_)
        return text_[vu.end() :] if vu else None

    assert runner_vlm.call_zone(payload_of, "get<|content_inv") is None
    assert runner_vlm.call_zone(payload_of, 'get<|content_invoke_tool_json|>{"na') is True
    assert runner_vlm.call_zone(payload_of, "<|content_thinking|>je pense") is False
    assert runner_vlm.call_zone(payload_of, "x" * 300) is False


def test_the_mlx_buffer_cache_is_capped():
    # The speculative loop of mlx-vlm never clears this cache: without a cap it fills the GPU memory.
    class FakeMx:
        limite = None

        def set_cache_limit(self, octets):
            self.limite = octets

    mx = FakeMx()
    runner_vlm.limit_mlx_cache(mx)
    assert mx.limite == 2 * 1024**3
