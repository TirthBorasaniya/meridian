"""Read the value of a clause that a rule can compare: the place whose law applies, or a length of
time.

A reader returns every value that the words allow. A rule decides only when there is exactly one, so
a clause with two notice periods is left to a person.
"""

import itertools
import re
from dataclasses import dataclass

from meridian.contracts.places import (
    ADJECTIVE_DICT,
    ALIAS_DICT,
    PARENT_DICT,
    PLACE_SET,
)

# ============= Text =============


def flat(text: str) -> str:
    """Return text with single spaces, so that long gaps cannot slow a pattern down."""
    return " ".join(text.split())


# ============= Places =============


def _any_of(name_list: list[str]) -> str:
    """Return a pattern for names in any case and spacing; longer names come first."""
    ordered = sorted(name_list, key=len, reverse=True)
    return "|".join(r"\s+".join(re.escape(word) for word in name.split()) for name in ordered)


PLACE_PATTERN = re.compile(
    rf"(?<!\w)(?:(?P<place>{_any_of([*PLACE_SET, *ALIAS_DICT])})(?!\w)"
    rf"|(?P<adjective>{_any_of(list(ADJECTIVE_DICT))})(?=\s+laws?\b))",
    re.IGNORECASE,
)
CANONICAL_DICT = {
    " ".join(name.lower().split()): place
    for name, place in {
        **{name: name for name in PLACE_SET},
        **ALIAS_DICT,
        **ADJECTIVE_DICT,
    }.items()
}
LAW_PATTERN = re.compile(r"\blaws?\b|\blegislation\b", re.IGNORECASE)
# what stands between "law" and the place that it is the law of
LAW_OF_PATTERN = re.compile(
    r"\b(?:laws?|legislation)\s+(?:of|in(?:\s+(?:force|effect)\s+in)?)\s+(?:the\s+)?"
    r"(?:[\w'\u2019]+\s+){0,3}?(?:of\s+)?(?:the\s+)?$",
    re.IGNORECASE,
)
PLACE_LAW_PATTERN = re.compile(r"^\s+(?:state\s+)?laws?\b", re.IGNORECASE)


def without_parents_of(place_set: set[str]) -> set[str]:
    """Leave out a country when one of its states or provinces is there too."""
    return place_set - {PARENT_DICT[place] for place in place_set if place in PARENT_DICT}


def read_places(text: str) -> set[str]:
    """
    Return the places whose law a clause names.

    With several places, those count that stand next to the word "law". The law of a country that
    comes with the law of its state is left out.
    """
    text = flat(text)
    if not LAW_PATTERN.search(text):
        return set()
    named_set: set[str] = set()
    governing_set: set[str] = set()
    for match in PLACE_PATTERN.finditer(text):
        name = " ".join(match.group().lower().split())
        place = CANONICAL_DICT[name]
        named_set.add(place)
        if (
            match["adjective"]
            or PLACE_LAW_PATTERN.match(text[match.end() :])
            or LAW_OF_PATTERN.search(text[max(0, match.start() - 90) : match.start()])
        ):
            governing_set.add(place)

    named_set = without_parents_of(named_set)
    governing_set = without_parents_of(governing_set) & named_set
    if len(named_set) > 1 and governing_set:
        return governing_set
    # a country can also stand in the name of a statute, next to the law of an unnamed state
    return named_set - (set(PARENT_DICT.values()) - governing_set)


# ============= Lengths of time =============

UNIT_WORD_LIST = [
    "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen", "eighteen", "nineteen",
]  # fmt: skip
TENS_WORD_LIST = ["twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]
NUMBER_DICT = {
    **{word: value for value, word in enumerate(UNIT_WORD_LIST, start=1)},
    **{word: value * 10 for value, word in enumerate(TENS_WORD_LIST, start=2)},
}
NUMBER_WORD = "|".join([*NUMBER_DICT, "hundred"])
DURATION_PATTERN = re.compile(
    rf"(?<![\w.])(?=[\w(])(?:(?P<words>(?:{NUMBER_WORD})(?:[\s-]+(?:and\s+)?(?:{NUMBER_WORD})){{0,4}})\b)?"
    r"\s*(?:\(\s*(?P<bracket>\d{1,4})\s*\)|(?P<digits>\d{1,4}))?"
    r"[\s-]*(?:(?P<kind>calendar|consecutive|full|additional|further|business|working)[\s-]*)?"
    r"(?P<unit>day|week|month|year)s?\b",
    re.IGNORECASE,
)
# one month or one year without a number
SINGLE_PATTERN = re.compile(
    r"\b(?:(?P<repeated>month|year)[\s-]+to[\s-]+(?P=repeated)"
    r"|an?\s+(?:additional|further|successive)\s+(?P<next>month|year)"
    r"|(?P<annual>annual|yearly)\s+(?:renewals?|extensions?|periods?|terms?|basis))\b",
    re.IGNORECASE,
)
JOINED_PATTERN = re.compile(r"\s*(?:,|and|,\s*and|plus)\s*", re.IGNORECASE)
DAYS_PER_UNIT = {"day": 1, "week": 7, "month": 30, "year": 360}


@dataclass(frozen=True)
class Duration:
    """A length of time as a contract states it."""

    count: int
    unit: str

    @property
    def days(self) -> int:
        """Days with months of 30 days, so that 3 months equal 90 days and 12 months a year."""
        return (
            360
            if (self.count, self.unit) == (365, "day")
            else self.count * DAYS_PER_UNIT[self.unit]
        )

    def __str__(self) -> str:
        return f"{self.count} {self.unit}{'' if self.count == 1 else 's'}"


def number_of_words(text: str) -> int:
    """Return the value of number words such as "one hundred and twenty"."""
    total = 0
    for word in re.findall(r"[a-z]+", text.lower()):
        if word == "hundred":
            total = max(total, 1) * 100
        elif word != "and":
            total += NUMBER_DICT[word]
    return total


# what tells a notice period from the length of a term
NOTICE_AFTER_PATTERN = re.compile(
    r"^['\u2019]?s?['\u2019]?\s*(?:(?!periods?\b|terms?\b|renewals?\b|unless\b)\w+\s+){0,3}?"
    r"(?:prior|before|notice|advance)\b",
    re.IGNORECASE,
)
NOTICE_BEFORE_PATTERN = re.compile(r"\bnotice\b(?:\s+[\w-]+){0,9}\s*$", re.IGNORECASE)
RENEWAL_BEFORE_PATTERN = re.compile(
    r"\b(?:successive|additional|further|consecutive|subsequent|another|"
    r"renew(?:s|ed|als?|able)?|extend(?:s|ed)?|extensions?)\b(?:\s+[\w-]+){0,6}\s*\(?$",
    re.IGNORECASE,
)


def _durations(text: str) -> list[tuple[Duration, int, int, bool]]:
    """Return every length of time with its range and whether its count is clear."""
    result = []
    for match in DURATION_PATTERN.finditer(text):
        words = number_of_words(match["words"]) if match["words"] else None
        digits = match["bracket"] or match["digits"]
        if words is None and digits is None:
            continue
        count = int(digits) if digits else words or 0
        o_clear = words is None or digits is None or words == count
        # business days have no fixed length in calendar days
        o_clear &= (match["kind"] or "").lower() not in {"business", "working"}
        result.append((Duration(count, match["unit"].lower()), match.start(), match.end(), o_clear))
    # "four years and six months" is one length, and half of it would be wrong
    for index, (one, other) in enumerate(itertools.pairwise(result)):
        if JOINED_PATTERN.fullmatch(text[one[2] : other[1]]) and one[0].unit != other[0].unit:
            result[index] = (*one[:3], False)
            result[index + 1] = (*other[:3], False)
    return result


def read_notice_periods(text: str) -> set[Duration] | None:
    """Return the lengths that are a notice period, or None when one of them is not clear."""
    text = flat(text)
    found = [
        (duration, o_clear)
        for duration, start, end, o_clear in _durations(text)
        if NOTICE_AFTER_PATTERN.match(text[end:])
        or NOTICE_BEFORE_PATTERN.search(text[max(0, start - 80) : start])
    ]
    return None if any(not o_clear for _, o_clear in found) else {item for item, _ in found}


def read_renewal_terms(text: str) -> set[Duration] | None:
    """Return the lengths of a renewal term, or None when one of them is not clear."""
    text = flat(text)
    found = [
        (duration, o_clear)
        for duration, start, end, o_clear in _durations(text)
        if not NOTICE_AFTER_PATTERN.match(text[end:])
        and RENEWAL_BEFORE_PATTERN.search(text[max(0, start - 80) : start])
    ]
    for match in SINGLE_PATTERN.finditer(text):
        unit = match["repeated"] or match["next"] or "year"
        found.append((Duration(1, unit.lower()), True))
    return None if any(not o_clear for _, o_clear in found) else {item for item, _ in found}
