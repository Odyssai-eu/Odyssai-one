"""Separation de la reflexion (`reasoning_content`) et de la reponse (`content`) dans le flux du runner.

Seul module de `engine/one/` qui importe `vendor.think`. Aucune table de balises ni nom de modele ici :
tout vient de `vendor.think`, en reproduisant exactement la construction d'etat d'OdyssAI-X.
"""

from __future__ import annotations

from vendor import think


class Splitter:
    """Etat d'une generation : `feed` rend (reasoning, content) pour chaque texte, `flush` le reliquat.

    Le decoupage tourne toujours, meme quand le filtre n'est pas actif : un modele qui ecrit lui-meme
    `<think>` est separe aussi.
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
    """`enable_thinking` effectif pour ce modele : la valeur demandee, sinon le defaut que le gabarit du
    modele applique reellement quand rien n'est demande (None : le gabarit decide)."""
    return think._resolve_enable_thinking(model, enable_thinking)


def map_effort(model: str | None, effort: str | None, enable_thinking: bool | None = None):
    """Traduit l'effort demande dans le vocabulaire du modele. Valeur vide : None.

    `enable_thinking` : la reflexion effective ; un effort qui la contredit n'est pas envoye aux modeles
    dont le gabarit refuse la contradiction."""
    if effort is None or effort == "":
        return None
    return think._effort_for_thinking(model, enable_thinking, think._map_reasoning_effort(model, effort))


def thinking_from_aliases(body: dict) -> bool | None:
    """Reflexion demandee sous une autre forme (`chat_template_kwargs`, `thinking` booleen ou objet).

    None : absent.
    """
    return think._thinking_from_aliases(body)


def effort_from_aliases(body: dict):
    """Effort demande sous une autre forme (`reasoning.effort`, `chat_template_kwargs.reasoning_effort`).

    None : absent.
    """
    return think._effort_from_aliases(body)
