"""Separation of reasoning (`reasoning_content`) and answer (`content`) in the runner stream.

The only module in `engine/one/` that imports `vendor.think`. No tag table or model name here:
everything comes from `vendor.think`, reproducing exactly OdyssAI-X's state construction.
"""

from __future__ import annotations

from vendor import think


class Splitter:
    """State of a generation: `feed` returns (reasoning, content) for each text, `flush` the remainder.

    Splitting always runs, even when the filter is not active: a model that writes
    `<think>` itself is separated too.
    """

    def __init__(
        self, model: str | None, enable_thinking: bool | None = None, reasoning_effort: str | None = None
    ):
        active = think._should_filter_think(model, enable_thinking)
        open_m, close_m = think._model_think_markers(
            model, reasoning_effort or think._default_reasoning_effort(model)
        )
        self._state: dict = {
            "in_think": active and think._seed_in_think(model, enable_thinking),
            "carry": "",
            "open": open_m,
            "close": close_m,
            "strip": think._model_think_strips(model),
        }

    def feed(self, text: str) -> tuple[str, str]:
        content, reasoning = think._split_think_stream(text, self._state)
        return reasoning, content

    def flush(self) -> tuple[str, str]:
        content, reasoning = think._flush_think_stream(self._state)
        return reasoning, content


def resolve_thinking(model: str | None, enable_thinking: bool | None) -> bool | None:
    """Effective `enable_thinking` for this model: the requested value, otherwise the default that the
    model template actually applies when nothing is requested (None: the template decides)."""
    return think._resolve_enable_thinking(model, enable_thinking)


def map_effort(model: str | None, effort: str | None, enable_thinking: bool | None = None):
    """Translates the requested effort into the model's vocabulary. Empty value: None.

    `enable_thinking`: the effective reasoning; an effort that contradicts it is not sent to models
    whose template refuses the contradiction."""
    if effort is None or effort == "":
        return None
    return think._effort_for_thinking(model, enable_thinking, think._map_reasoning_effort(model, effort))


def thinking_from_aliases(body: dict) -> bool | None:
    """Reasoning requested in another form (`chat_template_kwargs`, `thinking` boolean or object).

    None: absent.
    """
    return think._thinking_from_aliases(body)


def effort_from_aliases(body: dict):
    """Effort requested in another form (`reasoning.effort`, `chat_template_kwargs.reasoning_effort`).

    None: absent.
    """
    return think._effort_from_aliases(body)
