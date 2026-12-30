"""Edits of a contract, and the words that differ between an old and a new text.

A reviewer of the other side reads every struck word, so an edit is broken down to the words that
change. Texts that have little in common are replaced as a whole, because a mix of old and new words
is hard to read.
"""

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from typing import Literal

# ============= Constants =============

TOKEN_PATTERN = re.compile(r"\w+|\s+|[^\w\s]")
WORD_PATTERN = re.compile(r"\w")
# fewer unchanged words between two changes are changed along with them
MIN_KEPT_WORDS = 3
# below this share of unchanged words, the whole text is replaced
MIN_KEPT_SHARE = 0.4


# ============= Types =============


@dataclass(frozen=True)
class Edit:
    """
    New text for a range of the contract.

    With `o_paragraph`, nothing is replaced. The text becomes a new paragraph behind the one that
    ends at `end`, and it looks like the one at `start`.
    """

    start: int
    end: int
    text: str
    o_paragraph: bool = False

    def overlaps(self, other: "Edit") -> bool:
        """Return whether two edits touch the same words; new paragraphs can share a place."""
        o_replacing = not self.o_paragraph and not other.o_paragraph
        return o_replacing and self.start <= other.end and other.start <= self.end


@dataclass(frozen=True)
class Hunk:
    """Words that are replaced: a range of the old text and what stands there afterwards."""

    start: int
    end: int
    text: str


@dataclass(frozen=True)
class Segment:
    """A run of words that an edit keeps, deletes, or inserts."""

    kind: Literal["kept", "deleted", "inserted"]
    text: str


# ============= Difference =============


def _count_words(token_list: list[str]) -> int:
    return sum(bool(WORD_PATTERN.match(token)) for token in token_list)


def changed_words(old: str, new: str) -> list[Hunk]:
    """Return the replaced words, with ranges of `old`, in their order."""
    old_list, new_list = TOKEN_PATTERN.findall(old), TOKEN_PATTERN.findall(new)
    matcher = SequenceMatcher(None, old_list, new_list, autojunk=False)
    block_list = [
        [first, last, new_first, new_last]
        for kind, first, last, new_first, new_last in matcher.get_opcodes()
        if kind != "equal"
    ]
    joined: list[list[int]] = []
    for block in block_list:
        if joined and _count_words(old_list[joined[-1][1] : block[0]]) < MIN_KEPT_WORDS:
            joined[-1][1], joined[-1][3] = block[1], block[3]
        else:
            joined.append(block)
    kept = _count_words(old_list) - sum(
        _count_words(old_list[first:last]) for first, last, _, _ in joined
    )
    if kept < MIN_KEPT_SHARE * max(_count_words(old_list), _count_words(new_list)):
        joined = [[0, len(old_list), 0, len(new_list)]] if old != new else []
    for block in joined:
        # "ninety (90)" is struck with its closing bracket
        o_open = any(
            "".join(token_list).count("(") > "".join(token_list).count(")")
            for token_list in (old_list[block[0] : block[1]], new_list[block[2] : block[3]])
        )
        if (
            o_open
            and old_list[block[1] : block[1] + 1] == [")"] == new_list[block[3] : block[3] + 1]
        ):
            block[1] += 1
            block[3] += 1
    offset_list = [0]
    for token in old_list:
        offset_list.append(offset_list[-1] + len(token))
    return [
        Hunk(offset_list[first], offset_list[last], "".join(new_list[new_first:new_last]))
        for first, last, new_first, new_last in joined
    ]


def _hunks_of(old: str, new: str) -> list[Hunk]:
    """Return the replaced words; words that are only added behind a text strike nothing of it."""
    if old and old != new and new.startswith(old):
        return [Hunk(len(old), len(old), new[len(old) :])]
    return changed_words(old, new)


def smallest(edit: Edit, old: str) -> Edit:
    """
    Return an edit that covers only the words it changes, so that two can share a passage.

    `old` is the text that the edit replaces. An edit stays as it is when the smaller one would
    strike other words.
    """
    hunk_list = [] if edit.o_paragraph else _hunks_of(old, edit.text)
    if not hunk_list:
        return edit
    start, end = hunk_list[0].start, hunk_list[-1].end
    text = edit.text[start : len(edit.text) - (len(old) - end)]
    found = [
        Hunk(hunk.start + start, hunk.end + start, hunk.text)
        for hunk in changed_words(old[start:end], text)
    ]
    if found != hunk_list:
        return edit
    return replace(edit, start=edit.start + start, end=edit.start + end, text=text)


def segments_of(old: str, new: str) -> list[Segment]:
    """Return the old text with its changes, as a reader of the Word file sees it."""
    segment_list: list[Segment] = []
    position = 0
    for hunk in _hunks_of(old, new):
        for kind, text in (
            ("kept", old[position : hunk.start]),
            ("deleted", old[hunk.start : hunk.end]),
            ("inserted", hunk.text),
        ):
            if text:
                segment_list.append(Segment(kind, text))  # type: ignore[arg-type]
        position = hunk.end
    if old[position:]:
        segment_list.append(Segment("kept", old[position:]))
    return segment_list
