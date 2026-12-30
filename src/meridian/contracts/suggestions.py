"""Suggested edits: the words that the playbook proposes for a clause, and the place they go to.

A suggestion must never weaken our side. So the passage is first read for whose right or duty it
states, and nothing is offered when that is not clear. Where a rule read a value, only the value
changes, and the new words are read again: they have to meet the standard. A wording about a right
is added behind the passage and strikes nothing of it, because a passage can protect us in ways that
no wording knows of. Only the law of another place gives way to the approved wording as a whole.

A suggestion is never more than an offer. It reaches the Word file only after a person accepted it.
"""

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from meridian.contracts.document import PARAGRAPH_BREAK, ContractDocument, Paragraph
from meridian.contracts.edits import Edit
from meridian.contracts.findings import Finding, Place, State
from meridian.contracts.places import PLACE_SET
from meridian.contracts.playbook import (
    LengthRule,
    Outcome,
    PlaceRule,
    Position,
    Verdict,
    compare,
    lengths_in,
    places_in,
)
from meridian.contracts.rights import PartyNames, Side, is_about, names_cap, read_side
from meridian.contracts.values import mentions, with_length, with_place

# ============= Constants =============

WORD_PATTERN = re.compile(r"\w")
# a section with a full number in the main part, and not "(a)" or a section of an exhibit
MAIN_SECTION_PATTERN = re.compile(r"(?:Section|Article) (?P<number>\d+(?:\.\d+)*|[IVXLC]+)")
GENERAL_PATTERN = re.compile(r"\b(?:general|miscellaneous)\b", re.IGNORECASE)
# words at the end of a contract that belong to no clause
CLOSING_PATTERN = re.compile(
    r"in witness whereof|signature|intentionally (?:left )?blank|duly (?:authorized|executed)"
    r"|\bparties have (?:executed|signed|caused)|accepted and agreed|agreed and accepted|_{3,}"
    r"|^\W*(?:by|name|title|date|signed)\s*:",
    re.IGNORECASE,
)
# the words that tell what a paragraph is stand at its start
START_LENGTH = 80
MIN_CLAUSE_WORDS = 6
# the end of a sentence, and not the point of "Inc." or "No. 5"
SENTENCE_END = (
    r"(?<!\bInc)(?<!\bLtd)(?<!\bCorp)(?<!\bNo)(?<!\b[A-Z])[.!?][\"')\]\u201d\u2019]*(?=\s|$)"
)
SENTENCE_END_PATTERN = re.compile(SENTENCE_END)
SENTENCE_START_PATTERN = re.compile(rf"(?:{SENTENCE_END}|;)\s+")
# the last item of a list ends with a sentence, and the items before it do not
MAX_LIST_ITEMS = 20
# what a passage about the governing law can settle along with it
OTHER_MATTERS_PATTERN = re.compile(
    r"\b(?:courts?|jurisdiction|venue|arbitrat\w+|jury|waives?|attorneys?|injuncti\w+)\b",
    re.IGNORECASE,
)

HINT_NUMBER = "This contract has typed numbers, so the new paragraph has none. Add one with Change."
HINT_BOTH = "The change applies to both parties."
NOT_CLEAR = "It is not clear {question} here, so nothing is offered."
NOT_CLEAR_WITHOUT_NAMES = (
    "Enter the names of the parties at the top. Without them, it is not clear {question} here."
)
NO_CAP = "The passage names no amount as a cap, so our wording about caps is not offered."
NOTICE_NOT_CLEAR = (
    "We can end the contract, but the notice for that could not be read. So our wording is not "
    "offered."
)
NO_LENGTH = "Without one clear length of time, no change is offered."
NOT_ALONE = "The length of time cannot change alone here, so no change is offered."
STILL_THERE = "The passage also says {value} in another way, so no change is offered."
OTHER_MATTERS = (
    "The passage settles more than the law, such as the courts. Our wording would strike that too, "
    "so it is not offered."
)
NO_END = "The passage is part of a list without an end, so our wording has no place behind it."


# ============= Types =============


@dataclass(frozen=True)
class Proposal:
    """
    Where a change about one clause type goes, and the words that the playbook proposes for it.

    Without proposed words, the place is where a reviewer's own words would go.
    """

    edit: Edit
    o_suggested: bool
    # what the reviewer has to know about it
    hint_list: tuple[str, ...] = ()
    # why the playbook offers no words, although the clause can need a change
    refusal: str = ""
    # our wording is ready for a clause that the reviewer adds
    o_ready: bool = False


# ============= Passages =============


def _cut_at_paragraphs(document: ContractDocument, place: Place) -> list[Place]:
    """Return the parts of a passage in each of its paragraphs, because an edit stays in one."""
    part_list = []
    for paragraph in document.paragraphs:
        start, end = max(place.start, paragraph.start), min(place.end, paragraph.end)
        if start < end:
            part_list.append(Place(start, end, place.o_sure))
    return part_list


def _runs(document: ContractDocument, place_list: Sequence[Place]) -> list[Place]:
    """Return the passages with those joined that follow each other within a paragraph."""
    run_list: list[Place] = []
    for whole in place_list:
        for place in _cut_at_paragraphs(document, whole):
            last = run_list[-1] if run_list else None
            between = document.text[last.end : place.start] if last else PARAGRAPH_BREAK
            if last and PARAGRAPH_BREAK not in between and not WORD_PATTERN.search(between):
                run_list[-1] = Place(last.start, place.end, last.o_sure)
            else:
                run_list.append(place)
    return run_list


def _elsewhere(document: ContractDocument, chosen: Place, run_list: Sequence[Place]) -> list[str]:
    """Return a hint about passages of the clause that a change leaves as they are."""
    where_list = []
    for run in run_list:
        where = document.where(run.start)
        if run != chosen:
            o_near = where == document.where(chosen.start)
            where_list.append(f"another part of {where}" if o_near else where)
    if not where_list:
        return []
    names = ", ".join(dict.fromkeys(where_list))
    return [f"The clause also stands in {names}. This change does not touch it there."]


# ============= Values =============


def _value_left(position: Position, document: ContractDocument, edit: Edit) -> list[str]:
    """Return a hint when the paragraph still says the old value after a change."""
    rule, old = position.rule, document.text[edit.start : edit.end]
    paragraph = document.paragraph_at(edit.start)
    if rule is None or paragraph is None:
        return []
    value_list = (
        list(places_in([old]))
        if isinstance(rule, PlaceRule)
        else list((lengths_in(rule.reads, [old]) or {}).values())
    )
    rest = (
        document.text[paragraph.start : edit.start]
        + edit.text
        + document.text[edit.end : paragraph.end]
    )
    return [
        f"The paragraph also says {value} in another place. Check whether that has to change too."
        for value in value_list
        if mentions(rest, value)
    ]


def _with_standard_value(position: Position, text: str) -> str | None:
    """Return a passage whose value meets the standard, or None when more has to change."""
    rule = position.rule
    if rule is None:
        return None
    if isinstance(rule, PlaceRule):
        old = next(iter(places_in([text])), "")
        new = next((name for name in rule.standard if name in PLACE_SET), "")
        changed = with_place(text, old, new)
    else:
        changed = with_length(text, rule.reads, rule.standard_at_most)
    if changed is None or compare(rule, [changed]).outcome != Outcome.STANDARD:
        return None
    return changed


def _has_value(position: Position, text: str) -> bool:
    """Return whether the rule of a position reads something in a passage."""
    rule = position.rule
    if rule is None:
        return False
    return bool(
        places_in([text]) if isinstance(rule, PlaceRule) else lengths_in(rule.reads, [text])
    )


# ============= New clauses =============


def _text_of(document: ContractDocument, paragraph: Paragraph) -> str:
    return document.text[paragraph.start : paragraph.end]


def _o_closing(text: str) -> bool:
    """Return whether a paragraph belongs to the signatures and to no clause."""
    # a line with names on both sides has a tab between them
    o_names = len(text.split()) < MIN_CLAUSE_WORDS or "\t" in text
    return o_names or bool(CLOSING_PATTERN.search(text[:START_LENGTH]))


def _last_article(document: ContractDocument) -> list[int]:
    """
    Return the paragraphs of an article that a new clause can join: its heading and its sections.

    That is the article with the general terms, or else the last one of the main part.
    """
    number_dict: dict[int, str] = {}
    for index, item in enumerate(document.paragraphs):
        main = MAIN_SECTION_PATTERN.fullmatch(item.section) if item.o_own_section else None
        if main and not CLOSING_PATTERN.search(_text_of(document, item)[:START_LENGTH]):
            number_dict[index] = main["number"]
    index_list = list(number_dict)
    heading_list = [index for index in index_list if "." not in number_dict[index]]
    general_list = [
        index
        for index in heading_list
        if GENERAL_PATTERN.search(_text_of(document, document.paragraphs[index])[:START_LENGTH])
    ]
    if not heading_list:
        return index_list[-1:]
    first = (general_list or heading_list)[-1]
    article = [first]
    for index in index_list[index_list.index(first) + 1 :]:
        # up to the next heading, because drafts have sections 18.1 and 18.2 under heading 17
        if "." not in number_dict[index]:
            break
        article.append(index)
    return article


def place_for_new_clause(document: ContractDocument) -> tuple[Paragraph, Paragraph]:
    """
    Return the paragraph whose look a new clause gets, and the one that it stands behind.

    A new clause becomes the last section of the general terms. What belongs to the section before
    it stays in front of it, and signatures and exhibits stay behind it.
    """
    item_list = document.paragraphs
    article = _last_article(document)
    if not article:
        end_list = [
            index
            for index, item in enumerate(item_list)
            if CLOSING_PATTERN.search(_text_of(document, item)[:START_LENGTH])
            or (item.o_own_section and not item.section.startswith(("Section", "Article")))
        ]
        last = item_list[max(next((i for i in end_list if i), len(item_list)) - 1, 0)]
        return last, last
    # "16.4" and not "16.4.1", which is a part of it
    section_list = [index for index in article[1:] if item_list[index].section.count(".") == 1]
    like = behind = (section_list or article)[-1]
    section = item_list[like].section
    for index in range(like + 1, len(item_list)):
        item = item_list[index]
        if item.o_own_section:
            if not item.section.startswith((f"{section}.", f"{section}(")):
                break
        elif _o_closing(_text_of(document, item)):
            break
        behind = index
    # a title has another look than the text under it
    o_title = len(article) == 1 and len(_text_of(document, item_list[like]).split()) < (
        MIN_CLAUSE_WORDS
    )
    return item_list[behind if o_title else like], item_list[behind]


def _new_clause(position: Position, finding: Finding, document: ContractDocument) -> Proposal:
    """Return the place for a clause that the contract lacks, with our wording if it fits there."""
    like, behind = place_for_new_clause(document)
    o_ready = position.add_if_missing != "never"
    o_typed = document.kind == "word" and like.o_own_section and not like.label
    text = f"{position.title}. {position.wording if o_ready else ''}".strip()
    return Proposal(
        Edit(like.start, behind.end, text, o_paragraph=True),
        # an answer that is not in the contract says nothing about the clause
        o_suggested=position.add_if_missing == "suggest" and finding.state == State.NOT_FOUND,
        hint_list=(HINT_NUMBER,) if o_typed else (),
        o_ready=o_ready,
    )


# ============= Rights =============


def _place_behind(document: ContractDocument, place: Place) -> tuple[int, int] | None:
    """
    Return where words can go behind a passage: the start of the text in front of it, and the place.

    That is the end of the sentence. In a list, only the last item ends with a sentence. Returns
    None when there is no such place.
    """
    index = next(i for i, item in enumerate(document.paragraphs) if item.end >= place.end)
    for paragraph in document.paragraphs[index : index + MAX_LIST_ITEMS]:
        first = max(place.start, paragraph.start)
        for match in SENTENCE_END_PATTERN.finditer(document.text, first, paragraph.end):
            if match.end() >= place.end:
                return first, match.end()
    return None


def _whole_sentences(document: ContractDocument, place: Place) -> str:
    """Return a passage with the rest of its first and its last sentence."""
    paragraph = document.paragraph_at(place.start)
    start = paragraph.start if paragraph else place.start
    for match in SENTENCE_START_PATTERN.finditer(document.text, start, place.start):
        start = match.end()
    behind = _place_behind(document, place)
    return document.text[start : behind[1] if behind else place.end]


def _not_clear(position: Position, text: str, names: PartyNames) -> str:
    """Return why nothing is offered when a passage does not say whose right it is."""
    assert position.side is not None
    if position.side.reads == "whose liability is capped" and not names_cap(text):
        return NO_CAP
    message = NOT_CLEAR if names.we and names.they else NOT_CLEAR_WITHOUT_NAMES
    return message.format(question=position.side.reads)


def _side_of(
    position: Position, document: ContractDocument, place: Place, names: PartyNames
) -> Side | None:
    """Return whose right or duty a passage states; a passage can lack the start of its sentence."""
    if position.side is None:
        return None
    question, own = position.side.reads, document.text[place.start : place.end]
    whole = _whole_sentences(document, place)
    # a passage about something else does not count, but it can end in front of the amount of a cap
    if not is_about(question, whole if question == "whose liability is capped" else own):
        return None
    return read_side(question, own, names) or read_side(question, whole, names)


def _kept(document: ContractDocument, place: Place, refusal: str = "") -> Proposal:
    """Return a passage as it is, for a change in the reviewer's own words."""
    text = document.text[place.start : place.end]
    return Proposal(Edit(place.start, place.end, text), o_suggested=False, refusal=refusal)


def _with_our_wording(
    position: Position,
    document: ContractDocument,
    place_list: Sequence[Place],
    kept: Callable[[str], Proposal],
    names: PartyNames,
) -> Proposal:
    """Return the passage about a right with our wording behind it, if the wording is for it."""
    rule = position.side
    assert rule is not None
    side_dict = {place: _side_of(position, document, place, names) for place in place_list}
    if not any(side_dict.values()):
        passages = " ".join(document.text[place.start : place.end] for place in place_list)
        return kept(_not_clear(position, passages, names))
    ours = [place for place, side in side_dict.items() if side in {Side.WE, Side.BOTH}]
    if rule.ours_if_notice_over and ours:
        length_dict = lengths_in(
            "notice period", [_whole_sentences(document, place) for place in ours]
        )
        if not length_dict:
            return kept(NOTICE_NOT_CLEAR)
        if min(length_dict) <= rule.ours_if_notice_over.days:
            return kept(rule.otherwise)
    fitting = [place for place, side in side_dict.items() if side in rule.offer_for]
    if not fitting:
        return kept(rule.otherwise)
    behind = _place_behind(document, max(fitting, key=lambda place: place.end - place.start))
    if behind is None:
        return kept(NO_END)
    start, end = behind
    text = f"{document.text[start:end]} {position.wording}"
    return Proposal(Edit(start, end, text), o_suggested=True)


# ============= Entry point =============


def _with_other_value(
    position: Position,
    verdict: Verdict,
    document: ContractDocument,
    run_list: Sequence[Place],
    names: PartyNames,
) -> Proposal:
    """Return the passage with a value that meets the standard, or with our wording about a law."""
    valued_list = [
        run for run in run_list if _has_value(position, document.text[run.start : run.end])
    ]
    chosen = max(valued_list or run_list, key=lambda run: run.end - run.start)
    old = document.text[chosen.start : chosen.end]
    side = _side_of(position, document, chosen, names)
    if isinstance(position.rule, LengthRule):
        assert position.side is not None
        if verdict.outcome == Outcome.YOU_DECIDE:
            return _kept(document, chosen, NO_LENGTH)
        if side is None:
            return _kept(document, chosen, _not_clear(position, old, names))
        if side not in position.side.offer_for:
            return _kept(document, chosen, position.side.otherwise)
    changed = None if verdict.outcome == Outcome.YOU_DECIDE else _with_standard_value(position, old)
    if isinstance(position.rule, LengthRule):
        if changed is None:
            return _kept(document, chosen, NOT_ALONE)
        # "the end of such five-year term" would now point to a term that is not there
        for value in (lengths_in(position.rule.reads, [old]) or {}).values():
            if mentions(changed, value):
                return _kept(document, chosen, STILL_THERE.format(value=value))
    if changed is None and OTHER_MATTERS_PATTERN.search(old):
        return _kept(document, chosen, OTHER_MATTERS)
    edit = Edit(chosen.start, chosen.end, changed or position.wording)
    return Proposal(
        edit,
        o_suggested=True,
        hint_list=(
            *((HINT_BOTH,) if side == Side.BOTH else ()),
            *(_value_left(position, document, edit) if changed else ()),
            *_elsewhere(document, chosen, run_list),
        ),
    )


def propose(
    position: Position,
    finding: Finding,
    verdict: Verdict,
    document: ContractDocument,
    names: PartyNames,
) -> Proposal | None:
    """
    Return the place for a change about one clause type, with the playbook's words if it has any.

    Parameters
    ----------
    position : Position
        The position of the playbook.
    finding : Finding
        The passages of the contract.
    verdict : Verdict
        How the contract compares with the position. A clause that meets the standard gets no
        suggestion, and neither does a passage that the model is not sure of.
    document : ContractDocument
        The contract.
    names : PartyNames
        The names of the parties, which tell whose right a passage is about.
    """
    if finding.state in {State.WAITING, State.NOT_CHECKED}:
        return None
    if not finding.place_list:
        return _new_clause(position, finding, document)
    o_sure = finding.state == State.FOUND
    run_list = _runs(document, [item for item in finding.place_list if item.o_sure == o_sure])
    if not o_sure or verdict.outcome == Outcome.STANDARD:
        valued_list = [r for r in run_list if _has_value(position, document.text[r.start : r.end])]
        return _kept(document, max(valued_list or run_list, key=lambda run: run.end - run.start))
    if position.rule is None:
        longest = max(run_list, key=lambda run: run.end - run.start)
        return _with_our_wording(
            position,
            document,
            [place for place in finding.place_list if place.o_sure],
            lambda refusal: _kept(document, longest, refusal),
            names,
        )
    return _with_other_value(position, verdict, document, run_list, names)
