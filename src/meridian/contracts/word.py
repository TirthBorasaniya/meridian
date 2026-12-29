"""Read a Word file into text with places.

The text is that of the document body as if every tracked change were accepted. Automatic numbers
are not stored in the file, so they are counted and kept next to the text. Hidden text, footnotes,
and text boxes are left out and reported, because a reviewer has to know what was not checked.
"""

import copy
import io
import posixpath
import re
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass

from meridian.contracts.document import (
    PARAGRAPH_BREAK,
    ContractDocument,
    Paragraph,
    UnreadableError,
    plain_spaces,
)
from meridian.contracts.word_numbers import ParagraphNumber, W, WordNumbers
from meridian.contracts.xml_tree import Element, XmlError, parse_xml

# ============= Constants =============

RELATIONSHIP = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
ALTERNATE_CONTENT = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
# an entry can unpack to far more than the upload
MAX_PART_BYTES = 40 * 2**20
# date of a part that is new in the file, so that the same changes give the same bytes
NEW_PART_DATE = (1980, 1, 1, 0, 0, 0)
# elements that hold runs or paragraphs and do not change them
CONTAINER_SET = {
    f"{W}{name}"
    for name in ("hyperlink", "ins", "moveTo", "smartTag", "sdt", "sdtContent", "customXml")
} | {f"{W}fldSimple", f"{W}dir", f"{W}bdo"}
REMOVED_SET = {f"{W}del", f"{W}moveFrom"}
ADDED_SET = {f"{W}ins", f"{W}moveTo"}
OFF_SET = {"0", "false", "off"}

TYPED_NUMBER_PATTERN = re.compile(
    r"\s*(?:(?P<word>section|article)\s+)?"
    r"(?P<number>\d{1,3}(?:\.\d{1,3})+|\d{1,3}(?=[.)])|[IVXL]{1,7}(?=[.\s:]))(?=[.):\s])",
    re.IGNORECASE,
)
TYPED_ITEM_PATTERN = re.compile(r"\s*\(?(?P<item>[a-z]{1,4}|\d{1,2})\)\s")
ATTACHMENT_PATTERN = re.compile(
    r"\s*(?P<name>(?:exhibit|schedule|annex|appendix|attachment)\s+[A-Z0-9][\w-]{0,5})\s*(?:[:.\u2013\u2014-]|$)",
    re.IGNORECASE,
)

NOTICE_CHANGES = (
    "This file has tracked changes ({count}). The text is shown as if all of them were accepted."
)
NOTICE_HIDDEN = "This file has hidden text. It is not shown here and was not checked."
NOTICE_FOOTNOTES = "This file has footnotes. They are not shown here and were not checked."
NOTICE_BOXES = (
    "This file has text boxes or drawings. Text in them is not shown here and was not checked."
)


# ============= Package =============


class WordPackage:
    """The parts of a `.docx` file."""

    def __init__(self, data: bytes) -> None:
        try:
            self._archive = zipfile.ZipFile(io.BytesIO(data))
        except (zipfile.BadZipFile, ValueError) as error:
            raise UnreadableError("This Word file is damaged.") from error
        self.main = self.target("", "officeDocument") or "word/document.xml"

    def target(self, source: str, kind: str) -> str | None:
        """Return the part that `source` names for a relationship type."""
        folder, name = posixpath.split(source)
        relations = self.part(posixpath.join(folder, "_rels", f"{name}.rels"))
        for item in relations.iter(RELATIONSHIP) if relations is not None else ():
            o_inside = item.get("TargetMode") != "External"
            if (item.get("Type") or "").endswith(f"/{kind}") and o_inside:
                target = item.get("Target") or ""
                joined = target if target.startswith("/") else posixpath.join(folder, target)
                return posixpath.normpath(joined).lstrip("/")
        return None

    def related(self, kind: str) -> Element | None:
        """Return a part that the main document uses, such as `numbering`."""
        target = self.target(self.main, kind)
        return None if target is None else self.part(target)

    def names(self) -> list[str]:
        """Return the names of all parts."""
        return self._archive.namelist()

    def read(self, name: str) -> bytes | None:
        """Return the bytes of a part, or None when the file does not have it."""
        try:
            with self._archive.open(name) as handle:
                data = handle.read(MAX_PART_BYTES + 1)
        except KeyError:
            return None
        except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError) as error:
            raise UnreadableError("This Word file is damaged or has a password.") from error
        if len(data) > MAX_PART_BYTES:
            raise UnreadableError("This Word file is too large to read.")
        return data

    def part(self, name: str) -> Element | None:
        """Return the root of a part, or None when the file does not have it."""
        data = self.read(name)
        try:
            return None if data is None else parse_xml(data)
        except XmlError as error:
            raise UnreadableError("This Word file is damaged.") from error

    def with_parts(self, part_dict: dict[str, bytes]) -> bytes:
        """Return the file with parts replaced or added; everything else stays as it is."""
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            for info in self._archive.infolist():
                content = part_dict.get(info.filename, self.read(info.filename))
                # writing changes the entry, and this package still has to be readable
                archive.writestr(copy.copy(info), content or b"", info.compress_type)
            for name in sorted(part_dict.keys() - set(self.names())):
                info = zipfile.ZipInfo(name, NEW_PART_DATE)
                archive.writestr(info, part_dict[name], zipfile.ZIP_DEFLATED)
        return buffer.getvalue()


# ============= Text =============


@dataclass(frozen=True, slots=True)
class Fragment:
    """Text that one element of a run holds; a tab or a line break holds one character."""

    text: str
    run: Element
    element: Element
    # Word computes the text of a field anew, so a change in it would not last
    o_field: bool


def is_hidden(run: Element) -> bool:
    """Return whether a run is formatted as hidden text."""
    mark = run.find(f"{W}rPr", f"{W}vanish")
    return mark is not None and mark.get(f"{W}val", "1") not in OFF_SET


class WordText:
    """
    Collects the text of paragraphs and counts what is left out.

    Parameters
    ----------
    undone_set : frozenset of str
        Ids of tracked changes that are read as if they were rejected.
    """

    def __init__(self, undone_set: frozenset[str] = frozenset()) -> None:
        self.counter: Counter[str] = Counter()
        self._undone_set = undone_set
        self._field_depth = 0

    def of(self, element: Element, o_field: bool = False) -> list[Fragment]:
        """Return the text of a paragraph or of anything in it that holds runs."""
        fragment_list: list[Fragment] = []
        for child in element:
            o_undone = child.get(f"{W}id") in self._undone_set
            if child.tag == f"{W}r":
                fragment_list += self._run(child, o_field)
            elif child.tag in REMOVED_SET and not o_undone:
                self.counter["changes"] += 1
            elif child.tag in ADDED_SET and o_undone:
                continue
            elif child.tag in CONTAINER_SET | REMOVED_SET:
                self.counter["changes"] += child.tag in ADDED_SET
                fragment_list += self.of(child, o_field or child.tag == f"{W}fldSimple")
        return fragment_list

    def _run(self, run: Element, o_field: bool) -> list[Fragment]:
        """Return the text of a run."""
        text_list: list[tuple[str, Element]] = []
        for child in run:
            match child.tag.removeprefix(W):
                case "t" | "delText":
                    text_list.append((child.text, child))
                case "tab":
                    text_list.append(("\t", child))
                case "br" | "cr":
                    text_list.append(("\n", child))
                case "noBreakHyphen":
                    text_list.append(("-", child))
                case "fldChar":
                    step = {"begin": 1, "end": -1}.get(child.get(f"{W}fldCharType") or "", 0)
                    self._field_depth = max(0, self._field_depth + step)
                case "footnoteReference" | "endnoteReference":
                    self.counter["footnotes"] += 1
                case "drawing" | "pict" | "object":
                    self.counter["boxes"] += next(child.iter(f"{W}t"), None) is not None
                case _:
                    if child.tag == ALTERNATE_CONTENT:
                        self.counter["boxes"] += next(child.iter(f"{W}t"), None) is not None
        if any(text.strip() for text, _ in text_list) and is_hidden(run):
            self.counter["hidden"] += 1
            return []
        o_inside = o_field or self._field_depth > 0
        return [
            Fragment(plain_spaces(text), run, child, o_inside) for text, child in text_list if text
        ]

    def notices(self) -> list[str]:
        """Return what a reviewer has to know about the text."""
        notice_list = []
        if self.counter["changes"]:
            notice_list.append(NOTICE_CHANGES.format(count=self.counter["changes"]))
        if self.counter["hidden"]:
            notice_list.append(NOTICE_HIDDEN)
        if self.counter["footnotes"]:
            notice_list.append(NOTICE_FOOTNOTES)
        if self.counter["boxes"]:
            notice_list.append(NOTICE_BOXES)
        return notice_list


def paragraphs_of(element: Element) -> Iterator[Element]:
    """Yield the paragraphs of the body in order, through tables and content controls."""
    for child in element:
        if child.tag == f"{W}p":
            yield child
        elif child.tag in CONTAINER_SET or child.tag in {f"{W}tbl", f"{W}tr", f"{W}tc"}:
            yield from paragraphs_of(child)


# ============= Sections =============


class Sections:
    """
    Names the section of each paragraph from its number.

    A number such as 12.3 stands for itself. An item such as (a) belongs to the section above it.
    A paragraph without a number belongs to the last section, and an attachment starts anew.
    """

    def __init__(self) -> None:
        self._attachment = ""
        self._main = ""
        # the last item per list and level, below the main section
        self._path_dict: dict[tuple[str, int], str] = {}

    def _name(self, path: str) -> str:
        named = path if path[:1].isalpha() else f"Section {path}"
        return ", ".join(filter(None, (self._attachment, named)))

    def name(self, text: str, number: ParagraphNumber | None) -> tuple[str, bool]:
        """
        Return the section of a paragraph and whether the number is the paragraph's own.

        Parameters
        ----------
        text : str
            Text of the paragraph, which can start with a typed number.
        number : ParagraphNumber or None
            Its automatic number.
        """
        attachment = ATTACHMENT_PATTERN.match(text)
        if attachment and number is None:
            self._attachment = " ".join(attachment["name"].split()).title()
            self._main, self._path_dict = "", {}
            return self._attachment, True
        path = self._automatic(number) if number is not None else self._typed(text)
        if path:
            return self._name(path), True
        if self._main:
            return self._name(self._main), False
        return self._attachment, False

    def _automatic(self, number: ParagraphNumber) -> str:
        """Return the path of an automatic number and remember it for the items below it."""
        plain = number.label.strip(" .():")
        if number.o_complete and plain[-1:].isdigit():
            self._main, self._path_dict = plain, {}
            return plain
        above = [
            self._path_dict[number.list_id, level]
            for level in range(number.level)
            if (number.list_id, level) in self._path_dict
        ]
        parent = above[-1] if above else self._main
        path = f"{parent}({plain})" if parent else plain
        self._path_dict[number.list_id, number.level] = path
        return path

    def _typed(self, text: str) -> str:
        """Return the path of a number that is typed at the start of a paragraph."""
        typed = TYPED_NUMBER_PATTERN.match(text)
        if typed and (typed["word"] or typed["number"][0].isdigit()):
            number = typed["number"]
            o_article = (typed["word"] or "").lower() == "article"
            self._main = f"Article {number.upper()}" if o_article else number
            self._path_dict = {}
            return self._main
        item = TYPED_ITEM_PATTERN.match(text)
        if item and self._main:
            return f"{self._main}({item['item']})"
        return ""


# ============= Reading =============


@dataclass(frozen=True)
class WordParagraph:
    """A paragraph of the text with the elements that hold it; `start` is its first character."""

    element: Element
    fragment_list: list[Fragment]
    start: int


@dataclass(frozen=True)
class WordFile:
    """An open Word file: its parts, its text, and where in the main part the text stands."""

    package: WordPackage
    document: ContractDocument
    # in the order of `document.paragraphs`
    paragraph_list: list[WordParagraph]


def open_word(data: bytes, undone_set: frozenset[str] = frozenset()) -> WordFile:
    """
    Open a `.docx` file.

    Parameters
    ----------
    data : bytes
        The file.
    undone_set : frozenset of str
        Ids of tracked changes that are read as if they were rejected. All others are read as if
        they were accepted.

    Raises
    ------
    UnreadableError
        If the file is damaged, is no Word document, or has no text.
    """
    package = WordPackage(data)
    root = package.part(package.main)
    body = None if root is None else root.find(f"{W}body")
    if body is None:
        raise UnreadableError("This file is not a Word document (.docx).")
    numbers = WordNumbers(package.related("numbering"), package.related("styles"))
    collector, sections = WordText(undone_set), Sections()
    text = ""
    paragraph_list: list[Paragraph] = []
    word_list: list[WordParagraph] = []
    for element in paragraphs_of(body):
        added = element.find(f"{W}pPr", f"{W}rPr", f"{W}ins")
        if added is not None and added.get(f"{W}id") in undone_set:
            continue
        fragment_list = collector.of(element)
        content = "".join(fragment.text for fragment in fragment_list)
        # Word counts an empty paragraph as well when it has a number
        number = numbers.number_of(element.find(f"{W}pPr"))
        if not content.strip():
            continue
        section, o_own = sections.name(content, number)
        text += PARAGRAPH_BREAK if text else ""
        word_list.append(WordParagraph(element, fragment_list, len(text)))
        # the text keeps every character of the file, and the paragraph starts at its first word
        start = len(text) + len(content) - len(content.lstrip())
        text += content
        paragraph_list.append(
            Paragraph(
                start=start,
                end=len(text) - len(content) + len(content.rstrip()),
                label=number.label if number else "",
                section=section,
                o_own_section=o_own,
            )
        )
    if not text:
        raise UnreadableError("This Word file has no text.")
    document = ContractDocument(
        kind="word", text=text, paragraphs=paragraph_list, notices=collector.notices()
    )
    return WordFile(package, document, word_list)


def read_word(data: bytes) -> ContractDocument:
    """Return the text of a `.docx` file; raise `UnreadableError` when there is none."""
    return open_word(data).document
