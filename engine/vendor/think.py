"""Logique think : table des balises par modele et decoupe du raisonnement.

Fichier source d'Odyssai-one (repris d'OdyssAI-X@2ce345f le 2026-11-30) : un correctif se fait ici.
"""

from __future__ import annotations

from typing import Any, AsyncIterator, Awaitable, Callable, Optional, Union


# ──────────────────────────────────────────────────────────────────────────────
# <think>…</think> stream filter (#enable_thinking=False compat)
#
# Some chat templates ignore the `enable_thinking` Jinja variable and the
# model emits `<think>…</think>` blocks anyway — MiniMax M2.7 is the
# documented case (2026-05-18). Per-stream state machine that:
#
#   • routes content inside `<think>…</think>` to delta.reasoning_content
#     (Companion + most OpenAI-compatible clients pick this up as the
#     reasoning channel, displayed collapsed),
#   • routes everything else to delta.content as before,
#   • swallows the `<think>` / `</think>` markers themselves.
#
# Markers may straddle chunk boundaries (model emits a few tokens per
# event), so the function carries up to `len(longest_marker)-1` chars
# forward to next invocation. The carry is the LATEST tail that could
# still be a partial marker prefix — never a confirmed marker.
#
# When `enable_thinking=True` (user asked for thinking visible), we
# bypass the filter and pass content through unchanged, since the client
# explicitly wanted to see the markers.
# ──────────────────────────────────────────────────────────────────────────────
_THINK_OPEN = "<think>"


_THINK_CLOSE = "</think>"


# Per-model think markers. Most reasoning models wrap in <think>…</think>;
# MiniMax-M3 uses its own <mm:think>…</mm:think> pair (token 200059/200060).
# Without the right pair, the splitter seeds in_think=True, hunts for the
# wrong close marker forever, and traps the WHOLE answer in reasoning_content
# (content=null) — exactly M3's first-smoke symptom (2026-06-13).
_THINK_MARKERS = {
    "minimax-m3": ("<mm:think>", "</mm:think>"),
    # Kimi K3 envelope: <|open|>think<|sep|>REASONING<|close|>think<|sep|>
    # <|open|>response<|sep|>ANSWER<|close|>response<|sep|><|close|>message<|sep|>.
    # The CLOSE marker here is the RESPONSE open: it is emitted in BOTH modes
    # (thinking on and off), so seeding in_think=True is correct for both — a
    # no-think stream starts with it and flips to visible at offset 0, no ghost.
    # The stray <|close|>think<|sep|> lands in reasoning; the trailing envelope
    # tags are removed by _THINK_STRIP.
    "kimi-k3": ("<|open|>think<|sep|>", "<|open|>response<|sep|>"),
    # Inkling (thinking-machines) envelope, emitted by the model itself:
    #   <|content_thinking|>REASONING<|end_message|>
    #   <|message_model|><|content_text|>ANSWER<|end_message|>
    # Open = the thinking tag; close = the first <|end_message|> (thinking end).
    # The answer's envelope tags (<|message_model|>/<|content_text|>) + its
    # trailing <|end_message|> are removed by _THINK_STRIP. The model emits its
    # OWN open tag (not template-prefilled), so _seed_in_think returns False for
    # it — otherwise a no-think reply (no thinking block) would ghost.
    "inkling": ("<|content_thinking|>", "<|end_message|>"),
    # Tencent Hy4-preview: <think:opensource>…</think:opensource>, the open tag
    # prefilled by the template (reasoning_effort high, its default).
    "hy4": ("<think:opensource>", "</think:opensource>"),
    # Meta Muse-Spark-Open (harmony-like recipients, no <|channel|>): the model
    # opens its own reasoning message `to=self<|message|>…<|eom|>`, then answers
    # in `<|start|>assistant to=user<|message|>…` (stop on eos 200001/200008).
    "muse-spark": ("to=self<|message|>", "<|eom|>"),
    # Mistral-Large-4: [THINK]…[/THINK], written by the model itself (the
    # template prefills nothing, chat_template.jinja checked 2026-10-30).
    "mistral-large-4": ("[THINK]", "[/THINK]"),
    # Gemma 4: <|channel>thought\n…<channel|>ANSWER, written by the model itself
    # when thinking is on; nothing when it is off (gemma-4-e4b-it-6bit, checked
    # 2026-11-30 through the mlx-vlm runner of Odyssai-one).
    "gemma-4": ("<|channel>thought", "<channel|>"),
    # K2-Horizon: the template prefills <ifm|think> (effort high, its default);
    # medium and low use <ifm|think_fast> / <ifm|think_faster> — see
    # _model_think_markers (checked 2026-11-01, "…</ifm|think>391" in content).
    "k2-horizon": ("<ifm|think>", "</ifm|think>"),
    # ERNIE-5.5 (ErnieChatTokenizer, encoding_ernie.py): the template prefills
    # <ernie:think> in both modes; thinking off closes it in the prompt
    # (`<ernie:think></ernie:think>`), so the flag is honoured (checked
    # 2026-11-29 on the mxfp4h16 checkpoint).
    "ernie": ("<ernie:think>", "</ernie:think>"),
}


# Residual envelope tokens to erase from the SPLIT output (both channels).
# Kimi K3 closes its envelope with tags the (open, close) pair cannot cover.
_THINK_STRIP = {
    "kimi-k3": ("<|close|>response<|sep|>", "<|close|>message<|sep|>",
                "<|close|>think<|sep|>"),
    # Inkling answer-envelope tags + any residual thinking tag / trailing
    # end-message that the (open, close) pair doesn't consume.
    "inkling": ("<|message_model|>", "<|content_text|>",
                "<|content_thinking|>", "<|end_message|>"),
    # Muse-Spark answer envelope (longest first: replaced in order).
    "muse-spark": ("<|start|>assistant to=user<|message|>", "to=user<|message|>",
                   "<|start|>assistant", "<|message|>", "<|eom|>"),
}


def _model_think_strips(model_id: Optional[str]) -> tuple:
    needle = (model_id or "").lower()
    for key, toks in _THINK_STRIP.items():
        if key in needle:
            return toks
    return ()


_K2_THINK_TAG_BY_EFFORT = {"medium": "ifm|think_fast", "low": "ifm|think_faster"}


_K2_THINK_TAGS = ("ifm|think", "ifm|think_fast", "ifm|think_faster")


def _model_think_markers(model_id: Optional[str], effort=None) -> tuple[str, Union[str, tuple]]:
    """(open, close) for a model. close is one marker, or a tuple of markers
    that each end the thinking block (see _split_think_stream)."""
    needle = (model_id or "").lower()
    if "k2-horizon" in needle:
        tag = _K2_THINK_TAG_BY_EFFORT.get(_map_reasoning_effort(model_id, effort), "ifm|think")
        # The template prefills the effort's open tag, but K2 does not always
        # close with the matching one: in low effort, K2-Horizon-7B closed
        # <ifm|think_faster> with </ifm|think> on 23 of 43 emails (coeos-assistant
        # reader, 2026-11-29), and the whole answer landed in reasoning_content.
        # Any of the three close tags ends the block.
        return f"<{tag}>", (f"</{tag}>", *(f"</{t}>" for t in _K2_THINK_TAGS if t != tag))
    for key, pair in _THINK_MARKERS.items():
        if key in needle:
            return pair
    return _THINK_OPEN, _THINK_CLOSE


def _seed_in_think(model_id: Optional[str], enable_thinking) -> bool:
    """Should a filtered stream START already inside a think block?

    True for templates that PREFILL the open tag into the prompt (the model
    emits only the body + close): the classic auto-open family (M2, Qwen3.5/6,
    Step-3.7). M3 only prefills `<mm:think>` when thinking is EXPLICITLY
    enabled; in adaptive mode it emits its own open tag, so seeding True would
    eat the literal tag — seed False there and let the filter catch it.
    """
    if "minimax-m3" in (model_id or "").lower():
        return enable_thinking is True
    # Inkling emits its OWN <|content_thinking|> open tag (not template-prefilled),
    # in both thinking and no-think replies. Seeding True would trap a no-think
    # answer in reasoning until the trailing <|end_message|> (ghost). Let the
    # filter catch the literal open tag instead.
    if "inkling" in (model_id or "").lower():
        return False
    # MiMo emits its own `<think>` (the template prefills nothing when thinking
    # is on); seeding True would route the answer after `</think>`... into
    # reasoning and eat the literal open tag.
    if "mimo" in (model_id or "").lower():
        return False
    # Muse-Spark writes its own `to=self<|message|>` open; same rule as Inkling.
    if "muse-spark" in (model_id or "").lower():
        return False
    # Mistral-Large-4 writes its own [THINK]; same rule.
    if "mistral-large-4" in (model_id or "").lower():
        return False
    # Gemma 4 writes its own <|channel>thought; same rule.
    if "gemma-4" in (model_id or "").lower():
        return False
    return True


# Models whose chat_template auto-prefills `<think>\n` at the end of the
# prompt, leaving the model to emit just the reasoning body and a closing
# `</think>` tag. Without compensation, our filter never sees the open
# marker, stays in `in_think=False`, and lets the whole think body land in
# delta.content — exactly what the user wants to suppress.
#
# When the model_id matches one of these substrings (case-insensitive),
# the per-stream state starts with `in_think=True`. The first emitted
# `</think>` then transitions to visible-content mode as expected, and
# all reasoning before it gets routed to delta.reasoning_content.
#
# MiniMax M2's official docs (2026-05-20 update) explicitly say:
#   "The model's reasoning is wrapped in <think> tags within the
#    content field. Do not modify the content field."
# i.e. their stance is "don't disable thinking" — we route around them
# by treating the auto-opened block as reasoning and stripping the close.
# GLM-5.2 (glm_moe_dsa): template auto-opens <think> ; HONORS enable_thinking
# (off -> empty <think></think> baked in the prompt, no output block), like
# Qwen3.5/3.6 -> goes HERE only, NOT in _MODELS_IGNORE_ENABLE_THINKING_FLAG.
# Substring "glm-5.2" matches the concrete HF path (kernelpool/GLM-5.2-*, all quants).
_MODELS_AUTO_OPEN_THINK = ("minimax", "qwen3.5", "qwen3.6", "step-3.7", "step3p7", "glm-5.2",
                           # GLM-5.3 (gros DSA, alias avec points OU tirets:
                           # glm-5-3-q8h16) — auto-open think, vérifié 2026-08-29:
                           # sans ce match le raisonnement partait verbatim dans
                           # `content`.
                           "glm-5.3", "glm-5-3",
                           # DeepSeek V4.1 Flash — le template génération prime
                           # `<｜Assistant｜><think>` en thinking-ON (le modèle
                           # émet reasoning + `</think>` en CLAIR, pas de token
                           # spécial ; vérifié 2026-09-11 en streaming :
                           # `…Final one line.</think>Ils se croisent à 10h36.`).
                           # Sans ce match, aucun filtre ne tourne et le
                           # raisonnement + `</think>` partaient verbatim dans
                           # `content`. Honore enable_thinking (thinking-off →
                           # clean, pas de ghost) donc PAS dans _MODELS_IGNORE_*.
                           "deepseek-v4-1", "deepseek-v4.1", "deepseek-v41",
                           "kimi-k3", "inkling",
                           # Qwen3.8-Flash-Next (qwen4_exp) — chat_template.jinja
                           # primes `<think>\n` when thinking is on, the model
                           # emits reasoning + `</think>` in clear (vérifié en
                           # prod 2026-09-24 : reasoning_content vide, tout dans
                           # `content`). Thinking-off → `<think>\n\n</think>`
                           # vide, honoré → PAS dans _MODELS_IGNORE_*.
                           "qwen3.8", "qwen3-8-flash",
                           # Step-5-Preview (model_type step4, fuite du 2026-09-20) —
                           # chat_template.jinja termine le prompt par
                           # `<|im_start|>assistant\n<think>` ; le modèle émet le
                           # raisonnement + `</think>` en clair (vérifié 2026-09-24 sur
                           # hades : reasoning_content vide, tout dans `content`).
                           # Pas de kwarg enable_thinking dans le template
                           # (reasoning_effort seulement) → aussi dans _MODELS_IGNORE_*.
                           "step-5", "step5", "step4",
                           # MiMo-V2.6 (Xiaomi) — le template NE pré-ouvre PAS le
                           # bloc : thinking-on, le modèle émet lui-même `<think>`
                           # … `</think>` en clair ; thinking-off, le prompt se
                           # termine par `<think></think>` (honoré → PAS dans
                           # _MODELS_IGNORE_*). Vérifié 2026-09-29 sur le pool
                           # distribué mimo-v2.6-pro (vlm_runner) : tout partait
                           # dans `content`. Départ hors bloc : _seed_in_think.
                           # mlx_vlm.server (Flash) sépare déjà le raisonnement ;
                           # sans `<think>` dans le flux, le filtre laisse passer.
                           "mimo",
                           # Hy4-preview (hy_v4) — le template termine le prompt par
                           # `<think:opensource>` ; le modèle émet le raisonnement +
                           # `</think:opensource>` en clair (vérifié 2026-10-05 sur
                           # Argo : tout dans `content`). Marqueurs : _THINK_MARKERS.
                           "hy4",
                           # Muse-Spark-Open — le modèle ouvre lui-même son message de
                           # raisonnement `to=self<|message|>` (vérifié 2026-10-19 en
                           # pipeline : tout partait dans le texte). Marqueurs et
                           # enveloppe : _THINK_MARKERS / _THINK_STRIP ; départ hors
                           # bloc : _seed_in_think.
                           "muse-spark",
                           # Ling-3.1-flash (bailing_moe_v3) — le template termine le
                           # prompt par `<role>ASSISTANT</role>\n<think>` en thinking-ON
                           # (défaut), le modèle émet le raisonnement + `</think>` en
                           # clair (vérifié 2026-10-21 sur Argo : tout dans `content`).
                           # Thinking-off → `<think></think>` fermé, honoré → PAS dans
                           # _MODELS_IGNORE_*. Alias avec points OU tirets.
                           "ling-3.1", "ling-3-1",
                           # Ling-3.2-air : meme template (verifie 2026-11-27 sur le
                           # pool `ling-3-2-air-q8h16-gs32` : thinking-ON rendait
                           # « ...= 391.</think>391 » dans `content`, reasoning_content
                           # vide, temoin TMB en echec ; thinking-off rendait « 391 »).
                           "ling-3.2", "ling-3-2",
                           # Nanbeige4.3-33B — thinking-ON, le modèle émet le
                           # raisonnement + `</think>` en clair sans balise ouvrante
                           # (vérifié 2026-10-28 sur Hades : reasoning_content vide,
                           # tout dans `content`, témoin TMB en échec). Thinking-off
                           # → `content` propre, honoré → PAS dans _MODELS_IGNORE_*.
                           "nanbeige",
                           # Dory 2.0 (NVIDIA, dory2) — le template termine le prompt
                           # par `<|im_start|>assistant\n<think>\n` en thinking-ON
                           # (défaut), par `<think></think>` en thinking-off, honoré
                           # → PAS dans _MODELS_IGNORE_* (chat_template.jinja lu le
                           # 2026-12-24).
                           "dory",
                           # LFM3 (LiquidAI) — le template pré-ouvre `<think>`
                           # (chat_template.jinja officiel, vérifié 2026-10-29) :
                           # sans ce match tout le raisonnement partait dans
                           # `content`, témoin TMB en échec.
                           "lfm3",
                           # Mistral-Large-4 : [THINK]…[/THINK] écrit par le modèle,
                           # qui partait tel quel dans `content` (vérifié 2026-10-30,
                           # « [THINK]17 × 23 = 391.[/THINK]17 × 23 = 391. »).
                           "mistral-large-4",
                           # Gemma 4 : <|channel>thought…<channel|> écrit par le
                           # modèle, qui partait tel quel dans `content` (vérifié
                           # 2026-11-30, Odyssai-one). Honore enable_thinking.
                           "gemma-4",
                           # K2-Horizon : le template pré-ouvre <ifm|think> ;
                           # raisonnement + </ifm|think> partaient dans `content`
                           # (vérifié 2026-11-01 sur Argo).
                           "k2-horizon",
                           # Groot-*-261023 (GrootTeam) : fine-tunes élagués de
                           # Qwen3.8-Flash-Next (65B, template identique), GLM-5.3-Flash
                           # (238B) et DeepSeek-V4.1-Flash-1017 (280B) ; mêmes
                           # templates que leurs bases, mais le chemin ne contient
                           # aucune de leurs sous-chaînes. Vérifié 2026-11-01 sur
                           # Hades : raisonnement + `</think>` dans `content`, témoin
                           # TMB du Bench T en échec (65B). Le 19B passe par le
                           # chemin VL, qui sépare déjà.
                           "groot-65b", "groot-238b", "groot-280b",
                           # ERNIE-5.5: prefilled <ernie:think>, flag honoured
                           # (see _THINK_MARKERS).
                           "ernie",
                           # Qwen4-35B-A3B (qwen4_moe) : le gabarit termine le prompt par
                           # `<think>` ; raisonnement + `</think>` partaient dans `content`
                           # (mesure 2026-12-04 sur ultra-96c, build 40). enable_thinking
                           # false est honore (`<think></think>` pose par le gabarit).
                           "qwen4-35b")


# Subset of _MODELS_AUTO_OPEN_THINK that IGNORES the `enable_thinking`
# kwarg and always wraps reasoning in <think>...</think>. Per MiniMax M2
# docs (2026-05-20 update): "The model's reasoning is wrapped in <think>
# tags within the content field. Do not modify the content field."
# Qwen3.5 and Qwen3.6 honor the flag — when Companion sends
# enable_thinking=false they actually stop thinking, no filter needed.
# MiniMax-M2 doesn't honor it, so we MUST keep the filter on for it even
# when callers ask for no-thinking, otherwise the reasoning text leaks
# into `content` verbatim (`</think>` literal visible to the user).
# minimax-m3 added 2026-07-02, REMOVED 2026-07-08: the mlx-vlm VL serving
# path (m3vl) didn't honor enable_thinking=false because of an upstream
# mlx_vlm bug — enable_thinking=False was never mapped to the chat-template
# kwarg thinking_mode="disabled" (prompt_utils.py only handled the True
# case), so thinking_mode stayed undefined and M3's template fell back to
# adaptive. Patched locally on all mlx-vlm venvs (scripts/patches/
# mlx_vlm_thinking_mode_disabled.patch, applied by scripts/install-mlx-vlm.sh)
# — M3 now genuinely honors enable_thinking=false, so keeping it on this list
# would ghost every no-think answer into reasoning_content with empty
# content (the exact Companion-ghost failure this list exists to avoid for
# models that DO honor the flag — see Qwen3.5/3.6 note above).
_MODELS_IGNORE_ENABLE_THINKING_FLAG = ("minimax-m2", "step-3.7", "step3p7",
                                       # Step-5-Preview : toujours en thinking (pas de
                                       # enable_thinking dans le template), comme Step-3.7.
                                       "step-5", "step5", "step4",
                                       # K3 is always-thinking by design (reasoning_effort,
                                       # not enable_thinking) and emits its response envelope
                                       # in every mode — the filter must stay on to strip it.
                                       "kimi-k3",
                                       # Inkling likewise always thinks: verified 2026-08-09
                                       # that enable_thinking=false STILL emits its
                                       # <|content_thinking|> envelope, so the filter must stay
                                       # on in every mode to route it + strip the envelope tags.
                                       "inkling",
                                       # GLM-5.3 always thinks (dial = reasoning_effort
                                       # low/high/max, défaut max — pas de switch off).
                                       # Vérifié 2026-08-29: enable_thinking défaut off,
                                       # raisonnement émis quand même.
                                       "glm-5.3", "glm-5-3",
                                       # Groot-238B : fine-tune de GLM-5.3-Flash, même
                                       # logique de template (reasoning_effort seulement).
                                       "groot-238b",
                                       # Hy4-preview : pas d'enable_thinking dans le template
                                       # (reasoning_effort no_think/high seulement), il pense
                                       # donc quand même avec enable_thinking=false.
                                       "hy4",
                                       # Muse-Spark : reasoning_strength low/medium/high,
                                       # pas d'enable_thinking ; il raisonne dans tous les modes.
                                       "muse-spark",
                                       # MiniMax-M3.1 (Flash) pense toujours : son template code
                                       # en dur « Current thinking mode: adaptive » (aucun
                                       # thinking_mode lu) et l'API MiniMax renvoie 400 si
                                       # « disabled » est envoyé. Vérifié 2026-10-24 :
                                       # enable_thinking=false émet quand même <mm:think>…, qui
                                       # partait dans `content` (Bench A TMB). Le M3 non-.1
                                       # honore thinking_mode et reste hors liste.
                                       "minimax-m3.1", "minimax-m3-1",
                                       # Mistral-Large-4 : pas d'enable_thinking dans le
                                       # template, reasoning_effort low/medium/high
                                       # (défaut high) ; il raisonne dans tous les modes.
                                       "mistral-large-4", "k2-horizon")


# Models whose chat template reads a `reasoning_effort` system directive
# (OpenAI o-series convention: minimal/low/medium/high). Step-3.7-Flash is a
# reasoning-first "agent" model that ALWAYS opens a <think> block — there is
# no enable_thinking off-switch — but it honors a "Reasoning: <effort>" line
# injected into the system prompt. Without it the model defaults to heavy
# reasoning (Sophie, 2026-05-31: "énorme thinking sans qu'on puisse le mettre
# en false"). So default these to "minimal" when the caller didn't specify an
# effort, keeping them fast/agentic by default while still overridable per
# request (Companion Inference settings → reasoning_effort).
_MODELS_REASONING_EFFORT_DEFAULT = {
    "step-3.7": "minimal",
    "step3p7": "minimal",
}


# Per-model remap of the OpenAI-convention efforts (minimal/low/medium/high)
# onto what the model's chat template actually accepts. The Hy3 2026-07
# release template VALIDATES the value and raises TemplateError on anything
# outside no_think/low/high — which killed the pool at first inference when
# Companion sent its "medium" default (2026-07-08). Keyed by lowercase
# substring of the model id; inner map keyed by lowercase incoming effort.
# Values absent from the inner map pass through unchanged.
_MODELS_REASONING_EFFORT_MAP = {
    "hy3": {"minimal": "low", "medium": "high"},
    # GLM-5.3-Flash (model card 2026-08): template accepts low/high/max and
    # treats ANY other value as max — silently. "medium" therefore ran at max
    # budget (constat bench 27/08: budget 94k mangé par le thinking). Make
    # the equivalence explicit so it's a decision, not an accident; "minimal"
    # maps to low. Callers wanting mid-budget must pass "high".
    "glm-5-3": {"minimal": "low", "medium": "max"},
    "glm-5.3": {"minimal": "low", "medium": "max"},
    # Qwen3.8-Flash-Next (qwen4_exp): template VALIDATES the value and raises
    # jinja2.exceptions.TemplateError on anything outside xhigh/medium/low —
    # which killed the WHOLE batched rank-0 process (every in-flight request
    # on that replica) the first time the bench sent its "high" default
    # (2026-09-26, replica pool qwen3-8-flash-next). "high" has no equivalent
    # short of the top bucket; map it there. "minimal" -> low.
    "qwen3.8-flash-next": {"minimal": "low", "high": "xhigh"},
    # Groot fine-tunes: same templates as their bases (65B's chat_template.jinja is
    # byte-identical to Qwen3.8-Flash-Next's, 238B keeps GLM-5.3's effort logic).
    "groot-65b": {"minimal": "low", "high": "xhigh"},
    "groot-238b": {"minimal": "low", "medium": "max"},
    # Mistral-Large-4: template raises on anything outside low/medium/high.
    "mistral-large-4": {"minimal": "low", "none": "low", "xhigh": "high", "max": "high"},
    # K2-Horizon's template raises on anything but high/medium/low.
    "k2-horizon": {"minimal": "low", "none": "low", "xhigh": "high", "max": "high"},
    # Qwen4-35B-A3B : le gabarit leve hors de xhigh / high / low / off.
    "qwen4-35b": {"minimal": "low", "medium": "high", "max": "xhigh", "none": "off"},
    # ERNIE-5.5: encoding_ernie.py raises ValueError outside low/medium/high.
    "ernie": {"minimal": "low", "none": "low", "xhigh": "high", "max": "high"},
}


def _map_reasoning_effort(model_id: Optional[str], effort):
    """Translate a caller effort onto the model's accepted vocabulary.

    Accepts int OR str. DeepSeek V4.1 documents a CONTINUOUS integer effort
    (1-100); its template uses the value directly when it isn't a string and
    only maps low/high/max via effort_map — so a numeric STRING like "100"
    KeyErrors that map (no effect, 2026-09-11). Pass ints through, and coerce a
    numeric string to int so the continuous value reaches the model instead of
    dying in the low/high/max lookup. Word efforts keep the per-model mapping.
    """
    if effort is None or effort == "" or not model_id:
        return effort
    if isinstance(effort, int):
        return effort
    if isinstance(effort, str) and effort.strip().lstrip("-").isdigit():
        return int(effort.strip())
    needle = model_id.lower()
    for key, table in _MODELS_REASONING_EFFORT_MAP.items():
        if key in needle:
            return table.get(effort.lower(), effort)
    return effort


# Modeles dont le gabarit LEVE quand `enable_thinking` et l'effort se contredisent (false avec un
# effort, true avec `off`) : la requete entiere tombait en 500 (Qwen4-35B-A3B, mesure 2026-12-04).
# `enable_thinking` explicite l'emporte : l'effort contradictoire n'est pas envoye.
_MODELS_THINKING_FLAG_OVERRIDES_EFFORT = ("qwen4-35b",)


def _effort_for_thinking(model_id: Optional[str], enable_thinking, effort):
    """Effort (deja traduit) a envoyer au gabarit, ou None s'il contredit `enable_thinking`."""
    if enable_thinking is None or effort is None:
        return effort
    if not any(k in (model_id or "").lower() for k in _MODELS_THINKING_FLAG_OVERRIDES_EFFORT):
        return effort
    if (effort == "off") == bool(enable_thinking):
        return None
    return effort


def _model_auto_opens_think(model_id: Optional[str]) -> bool:
    if not model_id:
        return False
    needle = model_id.lower()
    return any(key in needle for key in _MODELS_AUTO_OPEN_THINK)


def _model_ignores_enable_thinking_flag(model_id: Optional[str]) -> bool:
    if not model_id:
        return False
    needle = model_id.lower()
    return any(key in needle for key in _MODELS_IGNORE_ENABLE_THINKING_FLAG)


# Modeles dont le gabarit, sans `enable_thinking`, repond directement SANS fermer la balise de
# reflexion qu'il a pre-ouverte : le decoupage ne peut pas savoir ou finit la reflexion. Pour eux,
# « non precise » vaut « desactive », pour le rendu comme pour le decoupage (ERNIE-5.5 : mesure
# 2026-12-02 sur ultra-256, la reponse entiere partait dans reasoning_content, content vide).
# LFM3-Omni : son gabarit pose `enable_thinking | default(false)`, a l'inverse de LFM3 texte et VL
# (default(true)) ; sans ce cas, la reponse partait dans reasoning_content (mesure 2026-12-08 sur .83).
_MODELS_UNSET_THINKING_IS_OFF = ("ernie", "lfm3-omni")


def _resolve_enable_thinking(model_id: Optional[str], enable_thinking):
    """`enable_thinking` effectif : la valeur demandee, ou False pour un modele de
    `_MODELS_UNSET_THINKING_IS_OFF` quand rien n'est demande. Sinon None (defaut du gabarit)."""
    if enable_thinking is None and any(k in (model_id or "").lower() for k in _MODELS_UNSET_THINKING_IS_OFF):
        return False
    return enable_thinking


def _should_filter_think(model_id: Optional[str], enable_thinking) -> bool:
    """Whether to split a <think> block off the wire into reasoning_content.

    Single source of truth shared by the local-pool path AND the Telemak
    proxy path so a model behaves identically however it's served (Sophie,
    2026-05-31: Step-3.7 dérouled the think on Argo-local while the proxy
    filtered it). Filter — and seed in_think=True, since these templates
    auto-OPEN the block with no leading tag — whenever the model auto-opens
    think:

      * thinking ON  → route the reasoning into the collapsed channel
        instead of letting it déroule into the answer.
      * thinking OFF but the model IGNORES the flag (MiniMax, Step-3.7) →
        it emits the block anyway, so keep filtering or `</think>` leaks
        into `content`.

    The ONLY no-filter case is a model that HONORS the flag with thinking
    explicitly off (Qwen3.5/3.6): it emits no block, so seeding in_think
    would trap its direct answer in reasoning_content → empty content →
    Companion ghost (observed 2026-05-30 on Qwen3.5-397B).
    """
    if enable_thinking is False and not _model_ignores_enable_thinking_flag(model_id):
        return False
    return _model_auto_opens_think(model_id)


def _default_reasoning_effort(model_id: Optional[str]) -> Optional[str]:
    """Per-model default `reasoning_effort` when the caller didn't pass one.

    Keeps reasoning-first models (Step-3.7) fast by default instead of running
    their heavy built-in default. Returns None for models that don't read the
    directive — passing it to them would just inject an unused system line.
    An explicit caller value always wins over this; this only fills the gap.
    """
    if not model_id:
        return None
    needle = model_id.lower()
    for key, eff in _MODELS_REASONING_EFFORT_DEFAULT.items():
        if key in needle:
            return eff
    return None


def _split_think_stream(text: str, state: dict) -> tuple[str, str]:
    """Take one chunk of streamed text, return (visible, reasoning).

    `state` is a mutable dict caller maintains between chunks. Initialize as
    `{"in_think": False, "carry": ""}` for a new stream. The function mutates
    it in place. On stream end, caller should flush state["carry"] into
    whichever bucket matches state["in_think"] — `_flush_think_stream` does
    that.
    """
    open_m = state.get("open", _THINK_OPEN)
    close_m = state.get("close", _THINK_CLOSE)
    # One close marker, or several that each end the block (K2-Horizon).
    closes = (close_m,) if isinstance(close_m, str) else tuple(close_m)
    strips = state.get("strip") or ()
    _markers = (open_m, *closes, *strips)
    max_partial = max(len(t) for t in _markers) - 1

    def _clean(chunk: str) -> str:
        for tok in strips:
            chunk = chunk.replace(tok, "")
        return chunk

    def _find_close(chunk: str) -> tuple[int, str]:
        """(index, marker) of the earliest close marker in `chunk`, longest
        first on a tie; (-1, "") when there is none."""
        best = (-1, "")
        for m in closes:
            i = chunk.find(m)
            if i != -1 and (best[0] == -1 or i < best[0] or (i == best[0] and len(m) > len(best[1]))):
                best = (i, m)
        return best

    def _holdback(chunk: str) -> int:
        """Longest suffix of `chunk` that is a proper prefix of any marker —
        that many chars must wait in carry or a marker could be emitted split
        across two chunks and never matched/stripped."""
        for n in range(min(len(chunk), max_partial), 0, -1):
            tail = chunk[-n:]
            if any(m.startswith(tail) for m in _markers):
                return n
        return 0
    text = state.get("carry", "") + (text or "")
    state["carry"] = ""
    visible_parts: list[str] = []
    reasoning_parts: list[str] = []

    while text:
        if state.get("in_think"):
            idx, cm = _find_close(text)
            if idx == -1:
                # No close marker — emit the body except a suffix that could
                # still start a marker on the next chunk.
                tail_len = _holdback(text)
                if len(text) > tail_len:
                    reasoning_parts.append(_clean(text[:-tail_len] if tail_len else text))
                state["carry"] = text[-tail_len:] if tail_len else ""
                text = ""
            else:
                reasoning_parts.append(_clean(text[:idx]))
                text = text[idx + len(cm):]
                state["in_think"] = False
        else:
            idx = text.find(open_m)
            stray, cm = _find_close(text)
            if stray != -1 and (idx == -1 or stray < idx):
                # Close with no open: MiniMax-M3.1 skips thinking by emitting
                # only `</mm:think>` (its template's "disabled" prefix), which
                # leaked into `content` (verified 2026-10-24). Drop the marker.
                visible_parts.append(_clean(text[:stray]))
                text = text[stray + len(cm):]
                continue
            if idx == -1:
                tail_len = _holdback(text)
                if len(text) > tail_len:
                    visible_parts.append(_clean(text[:-tail_len] if tail_len else text))
                state["carry"] = text[-tail_len:] if tail_len else ""
                text = ""
            else:
                visible_parts.append(_clean(text[:idx]))
                text = text[idx + len(open_m):]
                state["in_think"] = True

    return "".join(visible_parts), "".join(reasoning_parts)


def _flush_think_stream(state: dict) -> tuple[str, str]:
    """Flush any final carry — called once after the model's `done` event.
    Returns (visible, reasoning) for the residual."""
    carry = state.get("carry", "")
    state["carry"] = ""
    for tok in state.get("strip") or ():
        carry = carry.replace(tok, "")
    if not carry:
        return "", ""
    if state.get("in_think"):
        # Stream ended inside a think block — model didn't close it. Treat
        # remainder as reasoning so it isn't lost.
        return "", carry
    return carry, ""


def _thinking_from_aliases(d: dict) -> Optional[bool]:
    """Other spellings clients use for the thinking switch (2026-09-24).
    Undeclared, pydantic dropped them silently and the model thought anyway.
      - chat_template_kwargs.enable_thinking / .thinking  (vLLM / SGLang / LiteLLM)
      - thinking: bool                                   (some OpenAI-compat clients)
      - thinking: {"type": "enabled" | "disabled"}        (Anthropic shape)
    Returns None when none of them is set."""
    ctk = d.get("chat_template_kwargs")
    if isinstance(ctk, dict):
        for k in ("enable_thinking", "thinking"):
            if isinstance(ctk.get(k), bool):
                return ctk[k]
    t = d.get("thinking")
    if isinstance(t, bool):
        return t
    if isinstance(t, dict) and t.get("type") in ("enabled", "disabled"):
        return t["type"] == "enabled"
    return None


def _effort_from_aliases(d: dict) -> Optional[Union[int, str]]:
    """Other spellings of the effort dial: reasoning.effort (OpenRouter /
    Responses shape) and chat_template_kwargs.reasoning_effort."""
    r = d.get("reasoning")
    if isinstance(r, dict) and r.get("effort") not in (None, ""):
        return r["effort"]
    ctk = d.get("chat_template_kwargs")
    if isinstance(ctk, dict) and ctk.get("reasoning_effort") not in (None, ""):
        return ctk["reasoning_effort"]
    return None
