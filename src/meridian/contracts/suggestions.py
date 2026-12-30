"""Suggested edits: the words that the playbook proposes for a clause, and the place they go to.

Where a rule read a value, only the value changes, and the new words are read again: they have to
meet the standard. Everything else gets the approved wording in place of the passage. A suggestion
is never more than an offer. It reaches the Word file only after a person accepted it.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass, replace

from meridian.contracts.document import PARAGRAPH_BREAK, ContractDocument, Paragraph
from meridian.contracts.edits import Edit
from meridian.contracts.findings import Finding, Place, State
from meridian.contracts.places import PLACE_SET
from meridian.contracts.playbook import (
    Outcome,
    PlaceRule,
    Position,
    Verdict,
    compare,
    lengths_in,
    places_in,
)
from meridian.contracts.values import mentions, with_length, with_place

# ============= Constants =============

WORD_PATTERN = re.compile(r"\w")
# a section with a full number in the main part, and not "(a)" or a section of an exhibit
MAIN_SECTION_PATTERN = re.compile(r"Section \d+(?:\.\d+)*|Article (?:\d+|[IVXLC]+)")
GENERAL_PATTERN = re.compile(r"\b(?:general|miscellaneous)\b", re.IGNORECASE)
MAX_HEADING_LENGTH = 80
# lines at the end of a contract that belong to no clause
CLOSING_PATTERN = re.compile(
    r"in witness whereof|signature|intentionally (?:left )?blank|duly (?:authorized|executed)"
    r"|_{3,}|^\W*(?:by|name|title|date|signed)\s*:",
    re.IGNORECASE,
)
MIN_CLAUSE_WORDS = 6
HINT_NUMBER = "This contract has typed numbers, so the new paragraph has none. Add one with Change."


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


def place_for_new_clause(document: ContractDocument) -> tuple[Paragraph, Paragraph]:
    """
    Return the paragraph whose look a new clause gets, and the one that it stands behind.

    That is the last section of the general terms, or else of the main part. What belongs to that
    section stays in front of the new one, and signatures and exhibits stay behind it.
    """
    item_list = document.paragraphs
    main_list = [
        index
        for index, item in enumerate(item_list)
        if item.o_own_section
        and MAIN_SECTION_PATTERN.fullmatch(item.section)
        and not CLOSING_PATTERN.search(_text_of(document, item)[:MAX_HEADING_LENGTH])
    ]
    if not main_list:
        end_list = [
            index
            for index, item in enumerate(item_list)
            if CLOSING_PATTERN.search(_text_of(document, item)[:MAX_HEADING_LENGTH])
            or (item.o_own_section and not item.section.startswith(("Section", "Article")))
        ]
        last = item_list[max(next((i for i in end_list if i), len(item_list)) - 1, 0)]
        return last, last
    chosen = main_list[-1]
    for index in reversed(main_list):
        heading, number = _text_of(document, item_list[index]), item_list[index].section.split()[1]
        if "." not in number and GENERAL_PATTERN.search(heading[:MAX_HEADING_LENGTH]):
            below = (f"Section {number}.", f"Article {number}.")
            own_list = [i for i in main_list if item_list[i].section.startswith(below)]
            chosen = own_list[-1] if own_list else index
            break
    behind = chosen
    for index in range(chosen + 1, len(item_list)):
        item, text = item_list[index], _text_of(document, item_list[index])
        if item.o_own_section:
            if not item.section.startswith(f"{item_list[chosen].section}("):
                break
        elif CLOSING_PATTERN.search(text) or len(text.split()) < MIN_CLAUSE_WORDS:
            break
        behind = index
    return item_list[chosen], item_list[behind]


def _new_clause(position: Position, document: ContractDocument) -> Proposal:
    """Return the approved wording as a new paragraph."""
    like, behind = place_for_new_clause(document)
    o_typed = document.kind == "word" and like.o_own_section and not like.label
    return Proposal(
        Edit(like.start, behind.end, f"{position.title}. {position.wording}", o_paragraph=True),
        o_suggested=position.add_if_missing,
        hint_list=(HINT_NUMBER,) if o_typed else (),
    )


# ============= Entry point =============


def propose(
    position: Position, finding: Finding, verdict: Verdict, document: ContractDocument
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
    """
    if finding.state in {State.WAITING, State.NOT_CHECKED}:
        return None
    if not finding.place_list:
        proposal = _new_clause(position, document)
        # an answer that is not in the contract says nothing about the clause
        o_missing = finding.state == State.NOT_FOUND
        return replace(proposal, o_suggested=proposal.o_suggested and o_missing)
    o_sure = finding.state == State.FOUND
    run_list = _runs(document, [item for item in finding.place_list if item.o_sure == o_sure])
    valued_list = [
        run for run in run_list if _has_value(position, document.text[run.start : run.end])
    ]
    chosen = max(valued_list or run_list, key=lambda run: run.end - run.start)
    old = document.text[chosen.start : chosen.end]
    if not o_sure or verdict.outcome == Outcome.STANDARD:
        return Proposal(Edit(chosen.start, chosen.end, old), o_suggested=False)
    changed = None if verdict.outcome == Outcome.YOU_DECIDE else _with_standard_value(position, old)
    edit = Edit(chosen.start, chosen.end, changed or position.wording)
    left_list = _value_left(position, document, edit) if changed else []
    return Proposal(
        edit,
        o_suggested=True,
        hint_list=(*left_list, *_elsewhere(document, chosen, run_list)),
    )
