"""Turn the answers of the clause model into findings with exact places.

A quote counts only where the contract has the same words, and what is shown is cut from the
contract. Nothing the model said is hidden: a quote it is not sure of is shown as unsure, and an
answer that is not in the contract is reported.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from meridian.contracts.clause_model import Span, parse_quotes

# ============= Types =============


class State(StrEnum):
    """What is known about one clause type in one contract."""

    # the model reads the contract and has found nothing so far
    WAITING = "waiting"
    FOUND = "found"
    UNSURE = "unsure"
    NOT_FOUND = "not_found"
    # nobody asked the model about this type
    NOT_CHECKED = "not_checked"


@dataclass(frozen=True)
class Answer:
    """The model's answer about one clause type in one window.

    `chance` is the probability that it is right, and from `threshold` it counts as sure. Both come
    from the model folder.
    """

    clause: str
    window: Span
    text: str
    chance: float
    threshold: float

    @property
    def o_sure(self) -> bool:
        """Whether the model is sure enough of its quotes."""
        return self.chance >= self.threshold


@dataclass(frozen=True)
class Place:
    """A passage of the contract."""

    start: int
    end: int
    o_sure: bool


@dataclass(frozen=True)
class Finding:
    """What the model found for one clause type; `o_misquoted` marks text that is not there."""

    clause: str
    state: State
    place_list: tuple[Place, ...] = ()
    o_misquoted: bool = False


# ============= Places =============


def find_quote(quote: str, text: str) -> list[Span]:
    """
    Return every place where a text has the words of a quote.

    Every word has to match exactly. White space may differ, because line breaks and tabs carry no
    meaning in a contract.
    """
    pattern = r"\s+".join(re.escape(word) for word in quote.split())
    if not pattern:
        return []
    # not inside of a longer word, unless the quote is only there
    whole = rf"(?<!\w){pattern}(?!\w)"
    match_list = list(re.finditer(whole, text)) or list(re.finditer(pattern, text))
    return [match.span() for match in match_list]


def join_spans(span_list: Sequence[Span]) -> list[Span]:
    """Join spans that share text, such as one clause that was found in two windows."""
    joined: list[Span] = []
    for start, end in sorted(span_list):
        if joined and start < joined[-1][1]:
            joined[-1] = (joined[-1][0], max(joined[-1][1], end))
        else:
            joined.append((start, end))
    return joined


def finding_of(text: str, clause: str, answer_list: Sequence[Answer], window_count: int) -> Finding:
    """
    Return what the answers about one clause type say.

    Parameters
    ----------
    text : str
        The contract.
    clause : str
        The clause type.
    answer_list : sequence of Answer
        The answers about this type so far.
    window_count : int
        Windows of the contract; fewer answers mean that the reading goes on.
    """
    sure_list: list[Span] = []
    unsure_list: list[Span] = []
    o_misquoted = False
    for answer in answer_list:
        start, end = answer.window
        quote_list = parse_quotes(answer.text)
        found_list = [find_quote(quote, text[start:end]) for quote in quote_list or []]
        # one invented quote makes the whole answer doubtful
        o_broken = quote_list is None or not all(found_list)
        o_misquoted |= o_broken
        target = sure_list if answer.o_sure and not o_broken else unsure_list
        target += [(start + a, start + b) for spans in found_list for a, b in spans]
    sure_list = join_spans(sure_list)
    unsure_list = [
        (start, end)
        for start, end in join_spans(unsure_list)
        if not any(start < other_end and end > other for other, other_end in sure_list)
    ]
    place_list = [Place(*span, o_sure=True) for span in sure_list]
    place_list += [Place(*span, o_sure=False) for span in unsure_list]
    if sure_list:
        state = State.FOUND
    elif unsure_list or o_misquoted:
        state = State.UNSURE
    else:
        state = State.NOT_FOUND if len(answer_list) >= window_count else State.WAITING
    return Finding(clause, state, tuple(sorted(place_list, key=lambda p: p.start)), o_misquoted)
