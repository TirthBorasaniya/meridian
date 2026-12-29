"""Read a Word file into text with places.

The text is that of the document body as if every tracked change were accepted. Automatic numbers
are not stored in the file, so they are counted and kept next to the text. Hidden text, footnotes,
and text boxes are left out and reported, because a reviewer has to know what was not checked.
"""

import io
import posixpath
import re
import xml.etree.ElementTree as ET
import zipfile
import zlib
from collections import Counter
from collections.abc import Iterator

from meridian.contracts.document import (
    PARAGRAPH_BREAK,
    ContractDocument,
    Paragraph,
    UnreadableError,
    plain_spaces,
)
from meridian.contracts.word_numbers import ParagraphNumber, W, WordNumbers

# ============= Constants =============

RELATIONSHIP = "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship"
ALTERNATE_CONTENT = "{http://schemas.openxmlformats.org/markup-compatibility/2006}AlternateContent"
# an entry can unpack to far more than the upload
MAX_PART_BYTES = 40 * 2**20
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
        self.main = self._target("", "officeDocument") or "word/document.xml"

    def _target(self, source: str, kind: str) -> str | None:
        """Return the part that `source` names for a relationship type."""
        folder, name = posixpath.split(source)
        relations = self.part(posixpath.join(folder, "_rels", f"{name}.rels"))
        for item in relations.iter(RELATIONSHIP) if relations is not None else ():
            if item.get("Type", "").endswith(f"/{kind}") and item.get("TargetMode") != "External":
                target = item.get("Target", "")
                joined = target if target.startswith("/") else posixpath.join(folder, target)
                return posixpath.normpath(joined).lstrip("/")
        return None

    def related(self, kind: str) -> ET.Element | None:
        """Return a part that the main document uses, such as `numbering`."""
        target = self._target(self.main, kind)
        return None if target is None else self.part(target)

    def part(self, name: str) -> ET.Element | None:
        """Return the root of a part, or None when the file does not have it."""
        try:
            with self._archive.open(name) as handle:
                data = handle.read(MAX_PART_BYTES + 1)
        except KeyError:
            return None
        except (zipfile.BadZipFile, zlib.error, RuntimeError, NotImplementedError) as error:
            raise UnreadableError("This Word file is damaged or has a password.") from error
        if len(data) > MAX_PART_BYTES:
            raise UnreadableError("This Word file is too large to read.")
        # Word never writes a document type, and entities in one could blow up the text
        if b"<!DOCTYPE" in data:
            raise UnreadableError("This Word file is damaged.")
        try:
            return ET.fromstring(data)
        except ET.ParseError as error:
            raise UnreadableError("This Word file is damaged.") from error


# ============= Text =============


def is_hidden(run: ET.Element) -> bool:
    """Return whether a run is formatted as hidden text."""
    mark = run.find(f"{W}rPr/{W}vanish")
    return mark is not None and mark.get(f"{W}val", "1") not in OFF_SET


class WordText:
    """Collects the text of paragraphs and counts what is left out."""

    def __init__(self) -> None:
        self.counter: Counter[str] = Counter()

    def of(self, element: ET.Element) -> str:
        """Return the text of a paragraph or of anything in it that holds runs."""
        text = ""
        for child in element:
            if child.tag == f"{W}r":
                text += self._run(child)
            elif child.tag in REMOVED_SET:
                self.counter["changes"] += 1
            elif child.tag in CONTAINER_SET:
                self.counter["changes"] += child.tag in ADDED_SET
                text += self.of(child)
        return text

    def _run(self, run: ET.Element) -> str:
        """Return the text of a run."""
        text = ""
        for child in run:
            match child.tag.removeprefix(W):
                case "t":
                    text += child.text or ""
                case "tab":
                    text += "\t"
                case "br" | "cr":
                    text += "\n"
                case "noBreakHyphen":
                    text += "-"
                case "footnoteReference" | "endnoteReference":
                    self.counter["footnotes"] += 1
                case "drawing" | "pict" | "object":
                    self.counter["boxes"] += next(child.iter(f"{W}t"), None) is not None
                case _:
                    if child.tag == ALTERNATE_CONTENT:
                        self.counter["boxes"] += next(child.iter(f"{W}t"), None) is not None
        if text.strip() and is_hidden(run):
            self.counter["hidden"] += 1
            return ""
        return text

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


def paragraphs_of(element: ET.Element) -> Iterator[ET.Element]:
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


def read_word(data: bytes) -> ContractDocument:
    """
    Return the text of a `.docx` file.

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
    collector, sections = WordText(), Sections()
    text = ""
    paragraph_list: list[Paragraph] = []
    for element in paragraphs_of(body):
        content = plain_spaces(collector.of(element))
        # Word counts an empty paragraph as well when it has a number
        number = numbers.number_of(element.find(f"{W}pPr"))
        if not content.strip():
            continue
        section, o_own = sections.name(content, number)
        text += PARAGRAPH_BREAK if text else ""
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
    return ContractDocument(
        kind="word", text=text, paragraphs=paragraph_list, notices=collector.notices()
    )
