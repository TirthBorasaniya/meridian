"""Automatic paragraph numbers of a Word file.

Word computes them while it draws the page and stores only the rules, so a reader has to count too.
Paragraphs of one list definition share their counters. A paragraph restarts the deeper levels, and
a list can also be restarted by an override.
"""

import re
from dataclasses import dataclass, field

from meridian.contracts.xml_tree import Element

# ============= Constants =============

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
LEVEL_COUNT = 9
PLACEHOLDER_PATTERN = re.compile(r"%([1-9])")
ROMAN_LIST = (
    (1000, "m"), (900, "cm"), (500, "d"), (400, "cd"), (100, "c"), (90, "xc"), (50, "l"),
    (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i"),
)  # fmt: skip


# ============= XML helpers =============


def child_value(element: Element | None, path: str) -> str | None:
    """Return the `w:val` of a descendant, given as names separated by slashes."""
    if element is None:
        return None
    found = element.find(*(f"{W}{name}" for name in path.split("/")))
    return None if found is None else found.get(f"{W}val")


# ============= Number formats =============


def letters(number: int) -> str:
    """Return a, b, ..., z, aa, bb, ..., as Word continues after z."""
    index = number - 1
    return chr(ord("a") + index % 26) * (index // 26 + 1)


def roman(number: int) -> str:
    """Return a number in lowercase Roman numerals."""
    text = ""
    for value, symbol in ROMAN_LIST:
        text += symbol * (number // value)
        number %= value
    return text


def format_number(number: int, number_format: str) -> str:
    """Return a counter in a Word number format; formats that are not listed count in digits."""
    if number_format == "none":
        return ""
    if number < 1:
        return str(number)
    match number_format:
        case "lowerLetter":
            return letters(number)
        case "upperLetter":
            return letters(number).upper()
        case "lowerRoman":
            return roman(number)
        case "upperRoman":
            return roman(number).upper()
        case "decimalZero":
            return f"{number:02d}"
        case _:
            return str(number)


# ============= Rules =============


@dataclass(frozen=True)
class Level:
    """How one level of a list is numbered."""

    number_format: str = "decimal"
    text: str = ""
    start: int = 1
    # the level that restarts this one, counted from 1; 0 never restarts, None is every higher one
    restart: int | None = None
    o_legal: bool = False
    style_id: str | None = None

    @classmethod
    def from_xml(cls, element: Element) -> "Level":
        """Read a `w:lvl` element."""
        restart = child_value(element, "lvlRestart")
        return cls(
            number_format=child_value(element, "numFmt") or "decimal",
            text=child_value(element, "lvlText") or "",
            start=int(child_value(element, "start") or 1),
            restart=None if restart is None else int(restart),
            o_legal=element.find(f"{W}isLgl") is not None,
            style_id=child_value(element, "pStyle"),
        )


@dataclass
class NumberedList:
    """A `w:num`: the list definition it belongs to and what it changes there."""

    abstract_id: str
    level_dict: dict[int, Level] = field(default_factory=dict)
    start_dict: dict[int, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ParagraphNumber:
    """The number in front of a paragraph, its list and level, and whether it stands alone.

    A number such as 12.3 holds the number above it; an item such as (a) does not.
    """

    label: str
    list_id: str
    level: int
    o_complete: bool


# ============= Counting =============


class WordNumbers:
    """Counts the numbered paragraphs of one document; call `number_of` once per paragraph."""

    def __init__(self, numbering: Element | None, styles: Element | None) -> None:
        self._style_dict: dict[str, Element] = {}
        self._default_style: str | None = None
        for style in styles.iter(f"{W}style") if styles is not None else ():
            style_id = style.get(f"{W}styleId") or ""
            self._style_dict[style_id] = style
            if style.get(f"{W}type") == "paragraph" and style.get(f"{W}default") in ("1", "true"):
                self._default_style = style_id
        self._abstract_dict: dict[str, dict[int, Level]] = {}
        self._link_dict: dict[str, str] = {}
        self._list_dict: dict[str, NumberedList] = {}
        if numbering is not None:
            self._read_lists(numbering)
        self._count_dict: dict[str, list[int | None]] = {}
        self._restarted_set: set[tuple[str, int]] = set()

    def _read_lists(self, numbering: Element) -> None:
        """Read the list definitions and the lists that use them."""
        for abstract in numbering.iter(f"{W}abstractNum"):
            abstract_id = abstract.get(f"{W}abstractNumId") or ""
            self._abstract_dict[abstract_id] = {
                int(level.get(f"{W}ilvl") or 0): Level.from_xml(level)
                for level in abstract
                if level.tag == f"{W}lvl"
            }
            link = child_value(abstract, "numStyleLink")
            if link:
                self._link_dict[abstract_id] = link
        for item in numbering.iter(f"{W}num"):
            numbered = NumberedList(child_value(item, "abstractNumId") or "")
            for override in item:
                if override.tag != f"{W}lvlOverride":
                    continue
                level = int(override.get(f"{W}ilvl") or 0)
                start = child_value(override, "startOverride")
                if start is not None:
                    numbered.start_dict[level] = int(start)
                definition = override.find(f"{W}lvl")
                if definition is not None:
                    numbered.level_dict[level] = Level.from_xml(definition)
            self._list_dict[item.get(f"{W}numId") or ""] = numbered

    def _abstract_of(self, numbered: NumberedList) -> str:
        """Return the list definition, following one that is kept in a numbering style."""
        link = self._link_dict.get(numbered.abstract_id)
        linked_id = child_value(self._style_dict.get(link or ""), "pPr/numPr/numId")
        linked = self._list_dict.get(linked_id or "")
        return linked.abstract_id if linked is not None else numbered.abstract_id

    def _list_and_level(self, properties: Element | None) -> tuple[str | None, int | None, str]:
        """Return the list, the level if one is stated, and the style that names the list."""
        number_id = child_value(properties, "numPr/numId")
        level = child_value(properties, "numPr/ilvl")
        style_id = child_value(properties, "pStyle") or self._default_style
        list_style = style_id or ""
        seen_set: set[str] = set()
        while style_id and style_id not in seen_set and (number_id is None or level is None):
            seen_set.add(style_id)
            style = self._style_dict.get(style_id)
            if number_id is None:
                number_id = child_value(style, "pPr/numPr/numId")
            if level is None:
                level = child_value(style, "pPr/numPr/ilvl")
            style_id = child_value(style, "basedOn")
        return number_id, None if level is None else int(level), list_style

    def number_of(self, properties: Element | None) -> ParagraphNumber | None:
        """
        Count a paragraph and return its number.

        Parameters
        ----------
        properties : Element or None
            The `w:pPr` element of the paragraph.

        Returns
        -------
        number : ParagraphNumber or None
            None for a paragraph without a number or with a bullet.
        """
        number_id, stated_level, style_id = self._list_and_level(properties)
        numbered = self._list_dict.get(number_id or "")
        if number_id is None or numbered is None:
            return None
        abstract_id = self._abstract_of(numbered)
        level_dict = {**self._abstract_dict.get(abstract_id, {}), **numbered.level_dict}
        level = stated_level
        if level is None:
            level = next((n for n, item in level_dict.items() if item.style_id == style_id), 0)
        if level not in level_dict:
            return None
        counts = self._count_dict.setdefault(abstract_id, [None] * LEVEL_COUNT)
        # an override restarts a level when the list uses that level for the first time
        if level in numbered.start_dict and (number_id, level) not in self._restarted_set:
            self._restarted_set.add((number_id, level))
            counts[level] = None

        def start_of(index: int) -> int:
            return numbered.start_dict.get(index, level_dict.get(index, Level()).start)

        current = counts[level]
        counts[level] = start_of(level) if current is None else current + 1
        for deeper in range(level + 1, LEVEL_COUNT):
            restart = level_dict.get(deeper, Level()).restart
            if restart is None or level < restart:
                counts[deeper] = None

        definition = level_dict[level]
        if definition.number_format == "bullet":
            return None

        def replace(match: re.Match) -> str:
            index = int(match.group(1)) - 1
            count = counts[index]
            shown = level_dict.get(index, Level()).number_format
            return format_number(
                start_of(index) if count is None else count,
                "decimal" if definition.o_legal else shown,
            )

        label = PLACEHOLDER_PATTERN.sub(replace, definition.text).strip()
        if not label:
            return None
        shown_set = {int(digit) - 1 for digit in PLACEHOLDER_PATTERN.findall(definition.text)}
        return ParagraphNumber(label, abstract_id, level, level == 0 or bool(shown_set - {level}))
