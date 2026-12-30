"""A contract as text with exact places.

The text is the coordinate system of every citation: a quote is a character range of it, and what
the screen shows is cut from it. Paragraphs keep their range, their section number, and their page.
"""

import bisect
import logging
import re
import threading
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict

if TYPE_CHECKING:
    import pymupdf

logger = logging.getLogger(__name__)

# ============= Constants =============

# bump when a reader changes the text of a file, because stored places refer to that text
READER_VERSION = 2
PARAGRAPH_BREAK = "\n\n"
PDF_START = b"%PDF-"
# the PDF library works in one thread at a time
PDF_LOCK = threading.Lock()
# a running line ends this close to the right edge of the print and is this wide, as shares of the
# page; it has at least this many words, unlike a heading or the cell of a table
EDGE_SHARE = 0.12
WIDTH_SHARE = 0.5
MIN_LINE_WORDS = 6
FINISHED_PATTERN = re.compile(r"[.;:!?][\"')\]\u201d\u2019]*(?:\s+(?:and|or))?\s*$")
# what starts anew: "(a)", "12.", "B.", or the number at the foot of a page
NEW_START_PATTERN = re.compile(
    r"\s*(?:\(?(?:\d{1,3}(?:\.\d+)*|[a-z]|[ivx]{1,4})[.)]\s|\d{1,3}(?:\.\d+)+\s"
    r"|(?:page\s*)?(?:[a-z]\s*-\s*)?\d+\s*(?:of\s*\d+)?\s*$)",
    re.IGNORECASE,
)
ZIP_START = b"PK\x03\x04"
# old Word files and files with a password share this container
OLE_START = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


# Word files and PDFs use spaces that do not break a line. The clause model knows only plain ones,
# and it writes nonsense about a text without any
SPACE_DICT = dict.fromkeys([0x00A0, 0x1680, *range(0x2000, 0x200B), 0x202F, 0x205F, 0x3000], " ")


def plain_spaces(text: str) -> str:
    """Return text of the same length in which every kind of space is a plain one."""
    return text.translate(SPACE_DICT)


# ============= Types =============


class UnreadableError(ValueError):
    """A file that cannot be read; the message is written for the person who uploaded it."""


class Paragraph(BaseModel):
    """A paragraph and its place: the range in the text, the number, the section, and the page."""

    model_config = ConfigDict(frozen=True)

    start: int
    end: int
    # the automatic number that Word shows in front of the paragraph; it is not part of the text
    label: str = ""
    # the section the paragraph belongs to, such as "Section 12.3(a)"
    section: str = ""
    o_own_section: bool = False
    page: int | None = None


class ContractDocument(BaseModel):
    """The text of a contract, its paragraphs in order, and what was left out of the text."""

    kind: Literal["word", "pdf"]
    text: str
    paragraphs: list[Paragraph]
    notices: list[str] = []

    def index_at(self, position: int) -> int:
        """Return the number of the paragraph that holds a character, or -1 if none starts there."""
        return bisect.bisect_right(self.paragraphs, position, key=lambda item: item.start) - 1

    def paragraph_at(self, position: int) -> Paragraph | None:
        """Return the paragraph that holds a character, or the last one before it."""
        index = self.index_at(position)
        return self.paragraphs[index] if index >= 0 else None

    def where(self, position: int) -> str:
        """Return the place of a character in words that a reader can look up."""
        paragraph = self.paragraph_at(position)
        if paragraph is None:
            return ""
        if paragraph.page is not None:
            return f"Page {paragraph.page}"
        if not paragraph.section:
            return f"Paragraph {self.paragraphs.index(paragraph) + 1}"
        return paragraph.section if paragraph.o_own_section else f"Under {paragraph.section}"


# ============= PDF =============


def join_lines(block: str) -> str:
    """
    Return the lines of a printed paragraph as one text with single spaces.

    A line end says only where the paper ended. The clause model has learned from whole paragraphs
    and breaks off at a line end. A word that is cut at its hyphen keeps the hyphen.
    """
    # characters without a UTF-8 form cannot be stored or sent
    clean = block.replace("\0", "").encode("utf-8", errors="ignore").decode("utf-8")
    joined = ""
    for line in clean.splitlines():
        part = " ".join(line.split())
        o_cut = joined[-1:] == "-" and joined[-2:-1].isalpha()
        joined += part if not joined or o_cut else f" {part}" if part else ""
    return joined


def _paragraphs_of(page: "pymupdf.Page", flags: int) -> list[str]:
    """
    Return the printed paragraphs of a page.

    The library cuts a paragraph where the space between two lines differs a little. It goes on
    when its last line runs to the edge of the print and ends no sentence.
    """
    width = page.rect.width
    # per block the start, the end, and the words of its last line
    line_dict: dict[int, tuple[float, float, str]] = {}
    for block in page.get_text("dict", flags=flags)["blocks"]:
        for line in block.get("lines", []):
            words = "".join(span["text"] for span in line["spans"])
            if words.strip():
                line_dict[block["number"]] = (line["bbox"][0], line["bbox"][2], words)
    edge = max((end for _, end, _ in line_dict.values()), default=0.0)
    paragraph_list: list[str] = []
    o_open = o_capitals = False
    # the last values of a block are its number and what tells text from images
    for *_, content, number, kind in page.get_text("blocks", flags=flags):
        if kind != 0 or number not in line_dict:
            continue
        plain = plain_spaces(content)
        # a heading in capitals can fill a line, too
        if o_open and plain.isupper() == o_capitals and not NEW_START_PATTERN.match(plain):
            paragraph_list[-1] += f"\n{content}"
        else:
            paragraph_list.append(content)
        start, end, words = line_dict[number]
        o_capitals = words.isupper()
        o_running = (
            end - start > WIDTH_SHARE * width
            and end > edge - EDGE_SHARE * width
            and len(words.split()) >= MIN_LINE_WORDS
        )
        o_open = o_running and not FINISHED_PATTERN.search(plain)
    return paragraph_list


def read_pdf(data: bytes, max_pages: int) -> ContractDocument:
    """
    Return the text layer of a PDF with its paragraphs and their pages.

    Raises
    ------
    UnreadableError
        If the file is damaged, protected, too long, or has no text.
    """
    import pymupdf

    # warnings about a file would go to the terminal
    pymupdf.TOOLS.mupdf_display_errors(False)
    # a ligature such as "fi" is one character in a PDF and two letters in every quote
    flags = pymupdf.TEXTFLAGS_TEXT & ~pymupdf.TEXT_PRESERVE_LIGATURES
    try:
        with PDF_LOCK, pymupdf.open(stream=data, filetype="pdf") as pdf:
            if pdf.needs_pass:
                raise UnreadableError("This PDF is protected with a password.")
            if pdf.page_count > max_pages:
                raise UnreadableError(f"This PDF has more than {max_pages} pages.")
            page_list = [_paragraphs_of(page, flags) for page in pdf]
    except UnreadableError:
        raise
    except (RuntimeError, ValueError, pymupdf.mupdf.FzErrorBase) as error:
        logger.warning("pdf not readable", extra={"error": type(error).__name__})
        raise UnreadableError(
            "This PDF is damaged or uses a format that cannot be read."
        ) from error
    text = ""
    paragraph_list: list[Paragraph] = []
    for number, block_list in enumerate(page_list, start=1):
        for content in filter(None, map(join_lines, block_list)):
            text += PARAGRAPH_BREAK if text else ""
            start = len(text)
            text += content
            paragraph_list.append(Paragraph(start=start, end=len(text), page=number))
    if not text:
        raise UnreadableError("This PDF has no text. It may be a scan.")
    return ContractDocument(kind="pdf", text=text, paragraphs=paragraph_list)


# ============= Upload =============


def read_contract(data: bytes, max_characters: int, max_pages: int) -> ContractDocument:
    """
    Return the text of an uploaded contract; the content decides the type, not the file name.

    Raises
    ------
    UnreadableError
        If the file is no Word file or PDF, cannot be read, has no text, or is too long.
    """
    from meridian.contracts.word import read_word

    if data.startswith(PDF_START):
        document = read_pdf(data, max_pages)
    elif data.startswith(ZIP_START):
        document = read_word(data)
    elif data.startswith(OLE_START):
        raise UnreadableError(
            "This is an old Word file (.doc) or a file with a password. "
            "Save it as a .docx file without a password."
        )
    else:
        raise UnreadableError("This is not a Word file (.docx) or a PDF.")
    if len(document.text) > max_characters:
        raise UnreadableError(
            f"This contract has {len(document.text):,} characters. The limit is {max_characters:,}."
        )
    return document
