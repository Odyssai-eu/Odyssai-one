"""Separation reflexion / reponse : `one.reasoning.Splitter` et `map_effort`, sans serveur.

Les attentes decrivent ce que fait `vendor.think` pour ces noms de modele, elles ne le redefinissent pas.
"""

import pytest
from one import chat, reasoning

QWEN = "qwen3-0.6b-4bit"  # hors table : le modele ecrit lui-meme <think>
LING = "ling-3-2-air-q8h16-gs32"  # le template pre-ouvre <think>
MINIMAX = "minimax-m3"  # balises <mm:think> / </mm:think>
TEXT = "<think>raisonnement</think>réponse"


def run(splitter, chunks):
    """Donne chaque morceau au splitter, puis le flush. Rend (reflexion, reponse, pieces emises)."""
    reasoning_parts, content_parts = [], []
    for chunk in chunks:
        reasoning_text, content_text = splitter.feed(chunk)
        reasoning_parts.append(reasoning_text)
        content_parts.append(content_text)
    reasoning_text, content_text = splitter.flush()
    reasoning_parts.append(reasoning_text)
    content_parts.append(content_text)
    emitted = [piece for piece in reasoning_parts + content_parts if piece]
    return "".join(reasoning_parts), "".join(content_parts), emitted


def cut(text: str, size: int) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)]


def test_single_text_is_split_without_markers():
    splitter = reasoning.Splitter(QWEN)
    reasoning_text, content_text = splitter.feed(TEXT)
    flushed_reasoning, flushed_content = splitter.flush()
    assert reasoning_text + flushed_reasoning == "raisonnement"
    assert content_text + flushed_content == "réponse"


@pytest.mark.parametrize("size", [1, 2, 3, 5])
def test_cut_text_gives_same_result_and_no_marker_fragment(size):
    reasoning_text, content_text, emitted = run(reasoning.Splitter(QWEN), cut(TEXT, size))
    assert (reasoning_text, content_text) == ("raisonnement", "réponse")
    for piece in emitted:
        assert "<" not in piece and ">" not in piece, piece


def test_model_that_pre_opens_think_with_thinking_on():
    reasoning_text, content_text, _ = run(reasoning.Splitter(LING, True), ["raisonnement</think>391"])
    assert (reasoning_text, content_text) == ("raisonnement", "391")


def test_pre_open_model_with_thinking_unset_is_split_the_same():
    reasoning_text, content_text, _ = run(reasoning.Splitter(LING, None), ["raisonnement</think>391"])
    assert (reasoning_text, content_text) == ("raisonnement", "391")


def test_pre_open_model_with_thinking_off_has_no_reasoning():
    reasoning_text, content_text, _ = run(reasoning.Splitter(LING, False), ["391"])
    assert (reasoning_text, content_text) == ("", "391")


def test_stream_without_any_marker_is_all_content_and_nothing_held():
    splitter = reasoning.Splitter(QWEN)
    assert splitter.feed("bonjour le monde") == ("", "bonjour le monde")
    assert splitter.flush() == ("", "")


@pytest.mark.parametrize("tail", ["a <", "a <thi"], ids=["chevron-isole", "prefixe-de-balise"])
def test_trailing_partial_marker_is_released_at_flush(tail):
    reasoning_text, content_text, _ = run(reasoning.Splitter(QWEN), [tail])
    assert reasoning_text == ""
    assert content_text == tail


def test_model_specific_markers_are_split():
    reasoning_text, content_text, _ = run(
        reasoning.Splitter(MINIMAX, True), ["raisonnement</mm:think>réponse"]
    )
    assert (reasoning_text, content_text) == ("raisonnement", "réponse")


def test_model_writing_its_own_think_is_split_even_when_filter_is_off():
    # enable_thinking=False sur qwen3 : le filtre est inactif, mais le decoupage tourne toujours.
    reasoning_text, content_text, _ = run(reasoning.Splitter(QWEN, False), [TEXT])
    assert (reasoning_text, content_text) == ("raisonnement", "réponse")


def test_map_effort_empty_is_none():
    assert reasoning.map_effort(QWEN, "") is None
    assert reasoning.map_effort(QWEN, None) is None


def test_map_effort_translates_through_vendored_table():
    assert reasoning.map_effort("mistral-large-4", "xhigh") == "high"
    assert reasoning.map_effort(QWEN, "high") == "high"


# K2-Horizon : le modele de chat prefermine la balise de l'effort, mais ferme souvent avec une autre des
# trois balises (voir `_model_think_markers` dans vendor/think.py). Toute balise de fin ferme le bloc.
K2 = "/models/odyssai/K2-Horizon-7B-Q9"
K2_CLOSE_TAGS = ["</ifm|think>", "</ifm|think_fast>", "</ifm|think_faster>"]


def test_k2_low_effort_closed_with_high_tag():
    s = reasoning.Splitter(K2, reasoning_effort="low")
    reasoning_text, content = s.feed('Bref.\n</ifm|think>{"category": "act"}')
    r2, c2 = s.flush()
    assert content + c2 == '{"category": "act"}'
    assert reasoning_text + r2 == "Bref.\n"


@pytest.mark.parametrize("effort", ["low", "medium", "high"])
@pytest.mark.parametrize("close", K2_CLOSE_TAGS)
@pytest.mark.parametrize("size", [1, 4, 1000])
def test_k2_any_close_tag_ends_thinking_at_any_effort(effort, close, size):
    text = f"Bref.\n{close}391"
    reasoning_text, content_text, emitted = run(
        reasoning.Splitter(K2, reasoning_effort=effort), cut(text, size)
    )
    assert (reasoning_text, content_text) == ("Bref.\n", "391")
    for piece in emitted:
        assert "<" not in piece and ">" not in piece, piece


GEMMA = "mlx-community/gemma-4-e4b-it-6bit"  # le modele ecrit lui-meme <|channel>thought ... <channel|>
GEMMA_TEXT = "<|channel>thought\n17:05 + 1h50 = 18:55<channel|>Le train arrive à 18:55."


@pytest.mark.parametrize("size", [1, 3, len(GEMMA_TEXT)])
@pytest.mark.parametrize("enable_thinking", [None, True])
def test_gemma4_thought_channel_goes_to_reasoning(size, enable_thinking):
    splitter = reasoning.Splitter(GEMMA, enable_thinking)
    reasoning_text, content_text, _ = run(splitter, cut(GEMMA_TEXT, size))
    assert reasoning_text == "\n17:05 + 1h50 = 18:55"
    assert content_text == "Le train arrive à 18:55."


def test_gemma4_answer_without_thought_stays_whole():
    splitter = reasoning.Splitter(GEMMA, False)
    assert run(splitter, cut("Le train arrive à 18:55.", 2))[:2] == ("", "Le train arrive à 18:55.")


def test_ernie_without_the_flag_is_rendered_and_split_with_thinking_off():
    """ERNIE-5.5 sans `enable_thinking` : le runner recoit False et la reponse reste dans content."""
    model = "odyssai/ERNIE-5.5-Flash-Preview-mxfp4h16"
    body = {"messages": [{"role": "user", "content": "x"}]}
    assert chat.build_runner_request(body, model)["enable_thinking"] is False
    splitter = reasoning.Splitter(model, *chat.thinking_params(body, model))
    assert splitter.feed("391") == ("", "391")


def test_ernie_with_thinking_asked_keeps_its_reasoning_apart():
    model = "odyssai/ERNIE-5.5-Flash-Preview-mxfp4h16"
    body = {"messages": [{"role": "user", "content": "x"}], "enable_thinking": True}
    assert chat.build_runner_request(body, model)["enable_thinking"] is True
    splitter = reasoning.Splitter(model, *chat.thinking_params(body, model))
    reasoning_text, content = splitter.feed("17*23</ernie:think>391")
    tail = splitter.flush()
    assert reasoning_text + tail[0] == "17*23" and content + tail[1] == "391"


LFM3_OMNI = "LiquidAI/LFM3-Omni-2B-MLX-bf16"


def test_lfm3_omni_without_the_flag_answers_in_content():
    """Le gabarit de LFM3-Omni desactive la reflexion par defaut : la reponse reste dans content."""
    body = {"messages": [{"role": "user", "content": "x"}]}
    assert chat.build_runner_request(body, LFM3_OMNI)["enable_thinking"] is False
    splitter = reasoning.Splitter(LFM3_OMNI, *chat.thinking_params(body, LFM3_OMNI))
    assert splitter.feed("Paris.") == ("", "Paris.")


def test_lfm3_omni_with_thinking_asked_keeps_its_reasoning_apart():
    body = {"messages": [{"role": "user", "content": "x"}], "enable_thinking": True}
    splitter = reasoning.Splitter(LFM3_OMNI, *chat.thinking_params(body, LFM3_OMNI))
    r1, c1 = splitter.feed("capitale ?</think>Paris.")
    r2, c2 = splitter.flush()
    assert (r1 + r2, c1 + c2) == ("capitale ?", "Paris.")


def test_lfm3_text_keeps_its_template_default_of_thinking_on():
    body = {"messages": [{"role": "user", "content": "x"}]}
    model = "LiquidAI/LFM3-1.7B-MLX-bf16"
    assert "enable_thinking" not in chat.build_runner_request(body, model)
    r1, c1 = reasoning.Splitter(model).feed("capitale ?</think>Paris.")
    assert (r1, c1) == ("capitale ?", "Paris.")


def test_another_model_without_the_flag_keeps_the_default_of_its_template():
    body = {"messages": [{"role": "user", "content": "x"}]}
    assert "enable_thinking" not in chat.build_runner_request(body, "odyssai/Qwen3.8-27B-Q9h32")
    assert chat.thinking_params(body, "odyssai/Qwen3.8-27B-Q9h32")[0] is None


QWEN4 = "odyssai/Qwen4-35B-A3B-Q8h16"


def test_qwen4_reasoning_leaves_content_when_its_template_opened_the_block():
    s = reasoning.Splitter(QWEN4)
    r1, c1 = s.feed("17 x 20 = 340, plus 51.</think>391")
    r2, c2 = s.flush()
    assert (r1 + r2, c1 + c2) == ("17 x 20 = 340, plus 51.", "391")


def test_qwen4_thinking_off_answers_in_content():
    s = reasoning.Splitter(QWEN4, enable_thinking=False)
    r1, c1 = s.feed("391")
    r2, c2 = s.flush()
    assert (r1 + r2, c1 + c2) == ("", "391")


def test_qwen4_effort_stays_inside_the_template_vocabulary():
    assert [reasoning.map_effort(QWEN4, e) for e in ("minimal", "low", "medium", "high", "xhigh", "max")] == [
        "low",
        "low",
        "high",
        "high",
        "xhigh",
        "xhigh",
    ]


def test_qwen4_explicit_thinking_flag_drops_a_contradicting_effort():
    assert reasoning.map_effort(QWEN4, "high", False) is None
    assert reasoning.map_effort(QWEN4, "none", True) is None
    assert reasoning.map_effort(QWEN4, "none", False) == "off"
    assert reasoning.map_effort(QWEN4, "medium", True) == "high"
    assert reasoning.map_effort(QWEN, "high", False) == "high"


DORY = "netprojects/Nemotron-Labs-Dory2.0-4B-MLX-8bit"  # le template pre-ouvre <think>


@pytest.mark.parametrize("enable_thinking", [None, True])
def test_dory_pre_opened_think_goes_to_reasoning(enable_thinking):
    reasoning_text, content_text, _ = run(
        reasoning.Splitter(DORY, enable_thinking), ["raisonnement</think>391"]
    )
    assert (reasoning_text, content_text) == ("raisonnement", "391")
