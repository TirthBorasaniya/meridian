"""Compare findings with the positions of a playbook.

Code decides only what it can read without judgment: whether a place is on a list, and whether a
length of time is within a limit. It needs a passage that the model is sure of and exactly one
value in it. Everything else is left to a person, with the passage and the positions side by side.
"""

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from meridian.common.config import VersionedConfig
from meridian.contracts.findings import Finding, State
from meridian.contracts.places import GROUP_DICT, PLACE_SET
from meridian.contracts.rights import Question, Side
from meridian.contracts.values import Duration, read_lengths, read_places, without_parents_of

# ============= Constants =============

LENGTH_PATTERN = re.compile(r"(\d+) (day|week|month|year)s?")
BRACE_PATTERN = re.compile(r"\{(we|they)\}|[{}]")

# ============= Playbook file =============


def _parse_length(value: object) -> object:
    """Read a limit such as "60 days"."""
    match = LENGTH_PATTERN.fullmatch(value) if isinstance(value, str) else None
    if match is None:
        raise ValueError('write a length such as "60 days" or "12 months"')
    return Duration(int(match[1]), match[2])


class PlaceRule(BaseModel):
    """The place whose law governs is on one of two lists; any other place is unacceptable."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["place"]
    standard: list[str] = Field(min_length=1)
    fallback: list[str] = []

    @field_validator("standard", "fallback")
    @classmethod
    def _known_places(cls, value: list[str]) -> list[str]:
        unknown_list = [name for name in value if name not in PLACE_SET and name not in GROUP_DICT]
        if unknown_list:
            raise ValueError(f"unknown places: {', '.join(unknown_list)}")
        return value


class LengthRule(BaseModel):
    """A length of time is within one of two limits; anything longer is unacceptable."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    kind: Literal["length"]
    reads: Literal["renewal term", "notice period"]
    standard_at_most: Duration
    fallback_at_most: Duration

    _length = field_validator("standard_at_most", "fallback_at_most", mode="before")(_parse_length)

    @model_validator(mode="after")
    def _ordered(self) -> "LengthRule":
        if self.fallback_at_most.days < self.standard_at_most.days:
            raise ValueError("the fallback limit must not be below the standard limit")
        return self


class SideRule(BaseModel):
    """
    For whose right or duty a change is offered.

    A wording that limits a right of the other party would take the same right away from us. So the
    passage is read first, and nothing is offered when it does not say clearly whose right it is.
    """

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    reads: Question
    offer_for: list[Side] = Field(min_length=1)
    # we have the right already, and our wording gives more only if it takes a longer notice now
    ours_if_notice_over: Duration | None = None
    # what the reviewer reads when the right belongs to another side
    otherwise: str

    @field_validator("ours_if_notice_over", mode="before")
    @classmethod
    def _length(cls, value: object) -> object:
        return None if value is None else _parse_length(value)


class SideNames(BaseModel):
    """Words that contracts use for each side, such as "Customer" and "Supplier"."""

    model_config = ConfigDict(extra="forbid")

    we: list[str] = Field(min_length=1)
    they: list[str] = Field(min_length=1)


class Position(BaseModel):
    """What the company accepts for one clause type."""

    model_config = ConfigDict(extra="forbid")

    clause: str
    title: str
    standard: str
    fallback: str
    unacceptable: str
    # approved wording to propose; {we} and {they} stand for the names in the contract
    wording: str
    # what to do when the contract has no such clause, and what our wording is for then: it is
    # suggested, or it is there when the reviewer adds a clause, or it only fits an existing one
    if_missing: str
    add_if_missing: Literal["suggest", "allow", "never"] = "never"
    side: SideRule | None = None
    rule: Annotated[PlaceRule | LengthRule, Field(discriminator="kind")] | None = None

    @field_validator("wording")
    @classmethod
    def _known_names(cls, value: str) -> str:
        if any(match[1] is None for match in BRACE_PATTERN.finditer(value)):
            raise ValueError("a wording can use {we} and {they} and no other braces")
        return value

    @model_validator(mode="after")
    def _known_side(self) -> "Position":
        # the law of a place is nobody's right; every other wording helps one side only
        if self.side is None and not isinstance(self.rule, PlaceRule):
            raise ValueError("tell with `side` for whose right or duty a change is offered")
        return self


class Playbook(VersionedConfig):
    """configs/playbook.yaml."""

    name: str
    names: SideNames
    positions: list[Position] = Field(min_length=1)

    @field_validator("positions")
    @classmethod
    def _one_per_clause(cls, value: list[Position]) -> list[Position]:
        clause_list = [position.clause for position in value]
        if len(set(clause_list)) < len(clause_list):
            raise ValueError("a clause type has two positions")
        return value

    def position_for(self, clause: str) -> Position:
        """Return the position for a clause type."""
        for position in self.positions:
            if position.clause == clause:
                return position
        raise ValueError(f"the playbook has no position for {clause!r}")


# ============= Verdicts =============


class Outcome(StrEnum):
    """How a contract compares with a position."""

    STANDARD = "standard"
    FALLBACK = "fallback"
    UNACCEPTABLE = "unacceptable"
    YOU_DECIDE = "you_decide"
    # the model found nothing, which is no proof that there is nothing
    CONFIRM_MISSING = "confirm_missing"
    # the contract is still being read
    WAITING = "waiting"
    NOT_CHECKED = "not_checked"


@dataclass(frozen=True)
class Verdict:
    """An outcome and the reason for it, in words for the reviewer."""

    outcome: Outcome
    reason: str


def _listed(name_list: list[str]) -> str:
    """Join names as in a sentence."""
    return " and ".join(filter(None, (", ".join(name_list[:-1]), name_list[-1])))


def places_in(text_list: list[str]) -> set[str]:
    """Return the places whose law the passages of one clause name."""
    return without_parents_of(set().union(*(read_places(text) for text in text_list)))


def lengths_in(
    reads: Literal["renewal term", "notice period"], text_list: list[str]
) -> dict[int, Duration] | None:
    """Return the lengths in the passages of one clause by days, or None when one is not clear."""
    length_dict: dict[int, Duration] = {}
    for text in text_list:
        reading = read_lengths(reads, text)
        if reading is None:
            return None
        length_dict |= {length.days: length for length in reading}
    return length_dict


def _check_place(rule: PlaceRule, text_list: list[str]) -> Verdict:
    """Compare the place whose law governs with the lists."""
    place_set = places_in(text_list)
    if not place_set:
        return Verdict(Outcome.YOU_DECIDE, "No place could be read from this passage.")
    if len(place_set) > 1:
        names = _listed(sorted(place_set))
        return Verdict(Outcome.YOU_DECIDE, f"The contract names more than one place: {names}.")
    (place,) = place_set
    for outcome, name_list in (
        (Outcome.STANDARD, rule.standard),
        (Outcome.FALLBACK, rule.fallback),
    ):
        for name in name_list:
            if place == name:
                return Verdict(outcome, f"{place} is on the {outcome} list.")
            if place in GROUP_DICT.get(name, ()):
                return Verdict(outcome, f"{place} is on the {outcome} list ({name}).")
    return Verdict(Outcome.UNACCEPTABLE, f"{place} is on neither list.")


def _check_length(rule: LengthRule, text_list: list[str]) -> Verdict:
    """Compare a length of time with the limits."""
    length_dict = lengths_in(rule.reads, text_list)
    if length_dict is None:
        return Verdict(
            Outcome.YOU_DECIDE,
            f"The {rule.reads} is stated in business days or in two ways that differ.",
        )
    if not length_dict:
        return Verdict(Outcome.YOU_DECIDE, f"No {rule.reads} could be read from this passage.")
    if len(length_dict) > 1:
        names = _listed([str(length_dict[days]) for days in sorted(length_dict)])
        return Verdict(
            Outcome.YOU_DECIDE, f"The contract names more than one {rule.reads}: {names}."
        )
    ((days, length),) = length_dict.items()
    standard, fallback = rule.standard_at_most, rule.fallback_at_most
    if days <= standard.days:
        return Verdict(Outcome.STANDARD, f"{length} is within the standard limit of {standard}.")
    if days <= fallback.days:
        return Verdict(
            Outcome.FALLBACK,
            f"{length} is above the standard limit of {standard} and within the fallback limit "
            f"of {fallback}.",
        )
    return Verdict(Outcome.UNACCEPTABLE, f"{length} is above the fallback limit of {fallback}.")


def compare(rule: PlaceRule | LengthRule, text_list: list[str]) -> Verdict:
    """Compare the value in the passages of one clause with a rule."""
    if isinstance(rule, PlaceRule):
        return _check_place(rule, text_list)
    return _check_length(rule, text_list)


def check(position: Position, finding: Finding, text: str) -> Verdict:
    """
    Compare what was found for one clause type with its position.

    Parameters
    ----------
    position : Position
        The position of the playbook.
    finding : Finding
        The passages of the contract.
    text : str
        The contract; values are read from it and never from the model's answer.
    """
    if finding.state == State.WAITING:
        return Verdict(Outcome.WAITING, "The contract is still being read.")
    if finding.state == State.NOT_CHECKED:
        return Verdict(Outcome.NOT_CHECKED, "Nobody has looked for this clause.")
    if finding.state == State.NOT_FOUND:
        return Verdict(
            Outcome.CONFIRM_MISSING, "The model found no such clause. Check that it is missing."
        )
    if finding.state != State.FOUND:
        reason = (
            "The model is not sure that this is the clause."
            if finding.place_list
            else "The model gave an answer that is not in the contract, so there is no passage."
        )
        return Verdict(Outcome.YOU_DECIDE, reason)
    if position.rule is None:
        return Verdict(Outcome.YOU_DECIDE, "This position needs a person to compare it.")
    return compare(
        position.rule,
        [text[place.start : place.end] for place in finding.place_list if place.o_sure],
    )
