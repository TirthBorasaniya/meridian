"""Read the value of a clause that a rule can compare: the place whose law applies, or a length of
time. And write another value in its place.

A reader returns every value that the words allow. A rule decides only when there is exactly one, so
a clause with two notice periods is left to a person. A writer changes nothing but the value and
keeps the style of the contract, such as "sixty (60) days" for "ninety (90) days".
"""

import itertools
import re
from dataclasses import dataclass, replace

from meridian.contracts.places import (
    ADJECTIVE_DICT,
    ALIAS_DICT,
    CANADIAN_PROVINCE_LIST,
    COMMONWEALTH_SET,
    PARENT_DICT,
    PLACE_SET,
)

# ============= Text =============


def flat(text: str) -> str:
    """Return text with single spaces, so that long gaps cannot slow a pattern down."""
    return " ".join(text.split())


def replace_flat(text: str, change_list: list[tuple[int, int, str]]) -> str:
    """Return a text with new words for ranges of its flat form."""
    word_list = list(re.finditer(r"\S+", text))
    # for every character of the flat text its place in the original
    place_list: list[int] = []
    for word in word_list:
        place_list += [word.start() - 1] if place_list else []
        place_list += range(word.start(), word.end())
    for start, end, new in sorted(change_list, reverse=True):
        text = text[: place_list[start]] + new + text[place_list[end - 1] + 1 :]
    return text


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
# "State of" in front of a name, or the article of a name such as "the District of Columbia"
TITLE_PATTERN = re.compile(
    r"(?:(?P<title>\b(?:state|commonwealth|province|territory)) of|\bthe) $", re.IGNORECASE
)
# "made in the State of" tells where something happened
SCENE_PATTERN = re.compile(r"\b(?:in|at|within|from) (?:the )?(?:\w+ of )?$", re.IGNORECASE)


def without_parents_of(place_set: set[str]) -> set[str]:
    """Leave out a country when one of its states or provinces is there too."""
    return place_set - {PARENT_DICT[place] for place in place_set if place in PARENT_DICT}


def _named_places(text: str) -> list[tuple[re.Match[str], str, bool]]:
    """Return every place that a flat text names, and whether it stands next to "law"."""
    return [
        (
            match,
            CANONICAL_DICT[" ".join(match.group().lower().split())],
            bool(
                match["adjective"]
                or PLACE_LAW_PATTERN.match(text[match.end() :])
                or LAW_OF_PATTERN.search(text[max(0, match.start() - 90) : match.start()])
            ),
        )
        for match in PLACE_PATTERN.finditer(text)
    ]


def read_places(text: str) -> set[str]:
    """
    Return the places whose law a clause names.

    With several places, those count that stand next to the word "law". The law of a country that
    comes with the law of its state is left out.
    """
    text = flat(text)
    if not LAW_PATTERN.search(text):
        return set()
    found = _named_places(text)
    named_set = without_parents_of({place for _, place, _ in found})
    governing_set = without_parents_of({place for _, place, o_law in found if o_law}) & named_set
    if len(named_set) > 1 and governing_set:
        return governing_set
    # a country can also stand in the name of a statute, next to the law of an unnamed state
    return named_set - (set(PARENT_DICT.values()) - governing_set)


def _title_of(place: str) -> str:
    """Return what a state or province is called, as in "State of Delaware"."""
    if place in COMMONWEALTH_SET:
        return "Commonwealth"
    return "Province" if place in CANADIAN_PROVINCE_LIST else "State"


def with_place(text: str, old: str, new: str) -> str | None:
    """
    Return a passage under the law of another place, or None when more than a name would change.

    Both have to be states of one country, because a passage also names the country, its federal
    law, or its courts. Of several mentions, only those next to "law" change: the others can be the
    place of a court or of the signing.
    """
    if old == new or old not in PARENT_DICT or PARENT_DICT[old] != PARENT_DICT.get(new):
        return None
    line = flat(text)
    found = [(match, o_law) for match, place, o_law in _named_places(line) if place == old]
    match_list = [match for match, o_law in found if o_law]
    if not match_list and len(found) == 1 and not SCENE_PATTERN.search(line[: found[0][0].start()]):
        match_list = [found[0][0]]
    change_list = []
    for match in match_list:
        start, name, title = match.start(), new, _title_of(new)
        front = TITLE_PATTERN.search(line[:start])
        if front and front["title"] and front["title"].lower() != title.lower():
            start = front.start()
            name = f"{title.lower() if front['title'].islower() else title} of {new}"
        elif front and not front["title"] and not PLACE_LAW_PATTERN.match(line[match.end() :]):
            name = f"{title} of {new}"
        o_capitals = line[start : match.end()].isupper()
        change_list.append((start, match.end(), name.upper() if o_capitals else name))
    return replace_flat(text, change_list) if change_list else None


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


def words_of_number(number: int) -> str:
    """Return a number up to 999 in words, such as "one hundred twenty"."""
    hundreds, rest = divmod(number, 100)
    word_list = [f"{UNIT_WORD_LIST[hundreds - 1]} hundred"] if hundreds else []
    if rest >= 20:
        tens, unit = divmod(rest, 10)
        ending = f"-{UNIT_WORD_LIST[unit - 1]}" if unit else ""
        word_list.append(TENS_WORD_LIST[tens - 2] + ending)
    elif rest:
        word_list.append(UNIT_WORD_LIST[rest - 1])
    return " ".join(word_list)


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


@dataclass(frozen=True)
class Reading:
    """A length of time in a flat text, and whether its count is clear."""

    length: Duration
    match: re.Match[str]
    o_clear: bool = True


def _durations(text: str) -> list[Reading]:
    """Return every length of time that has a count."""
    result: list[Reading] = []
    for match in DURATION_PATTERN.finditer(text):
        words = number_of_words(match["words"]) if match["words"] else None
        digits = match["bracket"] or match["digits"]
        if words is None and digits is None:
            continue
        count = int(digits) if digits else words or 0
        o_clear = words is None or digits is None or words == count
        # business days have no fixed length in calendar days
        o_clear &= (match["kind"] or "").lower() not in {"business", "working"}
        result.append(Reading(Duration(count, match["unit"].lower()), match, o_clear))
    # "four years and six months" is one length, and half of it would be wrong
    for index, (one, other) in enumerate(itertools.pairwise(result)):
        o_joined = JOINED_PATTERN.fullmatch(text[one.match.end() : other.match.start()])
        if o_joined and one.length.unit != other.length.unit:
            result[index : index + 2] = replace(one, o_clear=False), replace(other, o_clear=False)
    return result


def _in_front_of(text: str, match: re.Match[str]) -> str:
    """Return the words in front of a match, as far as they can say what it is."""
    return text[max(0, match.start() - 80) : match.start()]


def _notice_periods(text: str) -> list[Reading]:
    """Return the lengths in a flat text that are a notice period."""
    return [
        item
        for item in _durations(text)
        if NOTICE_AFTER_PATTERN.match(text[item.match.end() :])
        or NOTICE_BEFORE_PATTERN.search(_in_front_of(text, item.match))
    ]


def _renewal_terms(text: str) -> list[Reading]:
    """Return the lengths in a flat text that are a renewal term."""
    found = [
        item
        for item in _durations(text)
        if not NOTICE_AFTER_PATTERN.match(text[item.match.end() :])
        and RENEWAL_BEFORE_PATTERN.search(_in_front_of(text, item.match))
    ]
    for match in SINGLE_PATTERN.finditer(text):
        unit = match["repeated"] or match["next"] or "year"
        found.append(Reading(Duration(1, unit.lower()), match))
    return found


LENGTH_READER_DICT = {"renewal term": _renewal_terms, "notice period": _notice_periods}


def read_lengths(reads: str, text: str) -> set[Duration] | None:
    """
    Return the lengths of time that a clause sets, or None when one of them is not clear.

    Parameters
    ----------
    reads : str
        "renewal term" or "notice period"; other lengths in the clause are left out.
    text : str
        The clause.
    """
    found = LENGTH_READER_DICT[reads](flat(text))
    return None if any(not item.o_clear for item in found) else {item.length for item in found}


# "year" in "two (2) year terms" has no plural
NOUN_AFTER_PATTERN = re.compile(
    r"^[\s-]+(?:additional\s+|renewal\s+|successive\s+)?(?:periods?|terms?|renewals?|extensions?)\b",
    re.IGNORECASE,
)
POSSESSIVE_PATTERN = re.compile(r"^['\u2019]s\b", re.IGNORECASE)


def _in_style_of(line: str, item: Reading, new: Duration) -> tuple[int, int, str] | None:
    """Return a length written like the one it replaces, with the range that it replaces."""
    match, end = item.match, item.match.end()
    if match["kind"] and match["unit"].lower() != new.unit:
        # nobody writes "calendar months"
        return None
    number = str(new.count)
    if match["words"]:
        words = words_of_number(new.count)
        if match["words"].isupper():
            words = words.upper()
        elif match["words"][0].isupper():
            words = words[0].upper() + words[1:]
        digits = f" ({number})" if match["bracket"] else f" {number}" if match["digits"] else ""
        number = words + digits
    elif match["bracket"]:
        number = f"({number})"
    if match["bracket"]:
        number_end = line.index(")", match.end("bracket")) + 1
    else:
        number_end = match.end("digits" if match["digits"] else "words")
    between, old_unit = line[number_end : match.start("unit")], line[match.start("unit") : end]
    # "two (2) year terms" and "90-day notice" have no plural
    o_noun = old_unit.lower() == match["unit"].lower() and (
        item.length.count != 1 or between == "-" or bool(NOUN_AFTER_PATTERN.match(line[end:]))
    )
    unit = new.unit if o_noun or new.count == 1 else f"{new.unit}s"
    possessive = POSSESSIVE_PATTERN.match(line[end:])
    if possessive and unit.endswith("s"):
        end += possessive.end()
        unit += possessive.group()[0]
    return match.start(), end, number + between + (unit.upper() if old_unit.isupper() else unit)


def with_length(text: str, reads: str, new: Duration) -> str | None:
    """Return a clause with another length of time, or None when more than a number would change."""
    line = flat(text)
    change_list = []
    for item in LENGTH_READER_DICT[reads](line):
        # "year to year" has no number
        o_counted = item.match.re is DURATION_PATTERN and 0 < new.count < 1000
        change = _in_style_of(line, item, new) if o_counted else None
        if change is None:
            return None
        change_list.append(change)
    return replace_flat(text, change_list) if change_list else None


def mentions(text: str, value: str | Duration) -> bool:
    """Return whether a text names a place or a length of time, for whatever reason."""
    line = flat(text)
    if isinstance(value, Duration):
        return any(item.length.days == value.days for item in _durations(line))
    return any(place == value for _, place, _ in _named_places(line))
