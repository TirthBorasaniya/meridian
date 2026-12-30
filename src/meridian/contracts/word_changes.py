"""Write edits into a Word file as tracked changes.

Only the bytes of the runs that change are replaced, so everything else in the file stays as it is.
The deleted words stay in the file and are marked as deleted, and new words are marked as inserted.
Rejecting all of it gives the original. An edit that touches a change of somebody else, a field, or
a link becomes a comment with the proposed text, because two changes in one place cannot be told
apart afterwards.
"""

import bisect
import itertools
import posixpath
import re
from collections import defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from xml.sax.saxutils import escape, quoteattr

from meridian.contracts.document import PARAGRAPH_BREAK, plain_spaces
from meridian.contracts.edits import Edit, Hunk, changed_words
from meridian.contracts.word import Fragment, WordFile, WordParagraph, open_word
from meridian.contracts.word_numbers import W
from meridian.contracts.xml_tree import Element, parse_xml

# ============= Constants =============

W_NAMESPACE = W.strip("{}")
SPACE_ATTRIBUTE = "{http://www.w3.org/XML/1998/namespace}space"
OFFICE_RELATIONSHIP = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
COMMENTS_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.comments+xml"
SIGNATURE_FOLDER = "_xmlsignatures/"
CONTENT_TYPES = "[Content_Types].xml"

# what may stand in a run that is cut or deleted
TEXT_TAG_SET = {
    f"{W}{name}" for name in ("rPr", "t", "tab", "br", "cr", "noBreakHyphen", "softHyphen")
} | {f"{W}lastRenderedPageBreak"}
# what may stand between two runs that belong to one edit
MARK_TAG_SET = {
    f"{W}{name}"
    for name in ("proofErr", "bookmarkStart", "bookmarkEnd", "commentRangeStart", "commentRangeEnd")
} | {f"{W}permStart", f"{W}permEnd"}
# parts of a format that belong to a change of somebody else or to a section
FOREIGN_TAG_SET = {
    f"{W}{name}"
    for name in ("ins", "del", "moveFrom", "moveTo", "rPrChange", "pPrChange", "sectPr", "rPr")
}
ENCODING_PATTERN = re.compile(rb"""<\?xml[^>]*encoding=["'](?!utf-?8["'])""", re.IGNORECASE)
NOT_XML_PATTERN = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
LINE_PATTERN = re.compile(r"\s*\n\s*")


class UnwritableError(ValueError):
    """A Word file that cannot take changes; the message is written for the reviewer."""

    def __init__(
        self, message: str = "This Word file is written in a way that cannot take changes."
    ) -> None:
        super().__init__(message)


# ============= Types =============


@dataclass(frozen=True)
class NamedEdit:
    """An edit and the short name of its reason, which goes into a comment."""

    edit: Edit
    name: str


@dataclass(frozen=True)
class WrittenFile:
    """A Word file with changes, and how many edits became tracked changes or only comments."""

    data: bytes
    tracked: int
    commented: int


# ============= Places =============


def paragraph_at(word: WordFile, position: int) -> WordParagraph:
    """Return the paragraph that holds a character of the text."""
    index = bisect.bisect_right(word.paragraph_list, position, key=lambda item: item.start) - 1
    return word.paragraph_list[max(index, 0)]


def _ranges(paragraph: WordParagraph) -> list[tuple[int, int, Fragment]]:
    """Return the pieces of a paragraph with their ranges in the text."""
    range_list = []
    start = paragraph.start
    for fragment in paragraph.fragment_list:
        range_list.append((start, start + len(fragment.text), fragment))
        start += len(fragment.text)
    return range_list


def _touched(paragraph: WordParagraph, start: int, end: int) -> list[Fragment]:
    """Return the pieces in a range; for an empty range the piece in front of it, or the first."""
    range_list = _ranges(paragraph)
    if start < end:
        return [fragment for first, last, fragment in range_list if first < end and last > start]
    for first, last, fragment in range_list:
        if first < start <= last or start == paragraph.start:
            return [fragment]
    return []


def _content(paragraph: WordParagraph, hunk_list: Sequence[Hunk]) -> str:
    """Return the text of a paragraph after changes in it."""
    content = "".join(fragment.text for fragment in paragraph.fragment_list)
    for hunk in sorted(hunk_list, key=lambda item: (item.start, item.end), reverse=True):
        start, end = hunk.start - paragraph.start, hunk.end - paragraph.start
        content = content[:start] + hunk.text + content[end:]
    return content


def _clean(edit: Edit) -> Edit:
    """Return an edit whose text can stand in XML and reads back as it was written."""
    text = NOT_XML_PATTERN.sub("", edit.text.replace("\r\n", "\n").replace("\r", "\n"))
    return replace(edit, text=plain_spaces(text))


def _lines(text: str) -> list[str]:
    """Return the paragraphs of new text."""
    return [line for line in LINE_PATTERN.split(text.strip()) if line]


def _hunks(word: WordFile, edit: Edit) -> list[Hunk]:
    """Return the words that an edit changes, with ranges of the whole text."""
    old = word.document.text[edit.start : edit.end]
    return [
        Hunk(edit.start + hunk.start, edit.start + hunk.end, hunk.text)
        for hunk in changed_words(old, edit.text)
    ]


def _o_free(word: WordFile, hunk: Hunk) -> bool:
    """Return whether nothing but plain runs of one paragraph is in the way of a change."""
    paragraph = paragraph_at(word, hunk.start)
    fragment_list = _touched(paragraph, hunk.start, hunk.end)
    last_position = _ranges(paragraph)[-1][1]
    if not fragment_list or hunk.end > last_position:
        return False
    run_list = [fragment.run for fragment in fragment_list]
    for fragment in fragment_list:
        o_plain = fragment.run.parent is paragraph.element and not fragment.o_field
        if not o_plain or fragment.run.find(f"{W}rPr", f"{W}rPrChange") is not None:
            return False
    child_list = paragraph.element.children
    first = next(i for i, child in enumerate(child_list) if child is run_list[0])
    last = next(i for i, child in enumerate(child_list) if child is run_list[-1])
    return all(
        child.tag in MARK_TAG_SET
        or (child.tag == f"{W}r" and all(item.tag in TEXT_TAG_SET for item in child))
        for child in child_list[first : last + 1]
    )


def _around_field(paragraph: Element, element: Element, o_start: bool) -> Element:
    """
    Return the run that starts or ends the field around a child of a paragraph, or the child.

    Word writes the text of a field anew and would drop a comment in it.
    """
    depth, first, o_inside = 0, element, False
    for child in paragraph.children:
        for mark in child.iter(f"{W}fldChar"):
            match mark.get(f"{W}fldCharType"):
                case "begin":
                    if depth == 0:
                        first, o_inside = child, False
                    depth += 1
                case "end":
                    depth = max(0, depth - 1)
        o_inside = o_inside or child is element
        if o_inside and depth == 0:
            return first if o_start else child
    return element


def _behind(word: WordFile, edit: Edit) -> WordParagraph:
    """Return the paragraph behind which a new one goes."""
    return paragraph_at(word, max(edit.end - 1, 0))


def _o_in_table(paragraph: WordParagraph) -> bool:
    element: Element | None = paragraph.element
    while element is not None and element.tag != f"{W}tc":
        element = element.parent
    return element is not None


def is_trackable(word: WordFile, edit: Edit) -> bool:
    """Return whether an edit can be written as a tracked change and not only as a comment."""
    if edit.o_paragraph:
        return not _o_in_table(_behind(word, edit))
    return all(_o_free(word, hunk) for hunk in _hunks(word, edit))


# ============= Writing =============


class _Writer:
    """Collects replacements of bytes in the main part of one file."""

    def __init__(self, word: WordFile, author: str, moment: datetime) -> None:
        self._word = word
        self._data = word.package.read(word.package.main) or b""
        root = parse_xml(self._data)
        self._prefix = _prefix_of(self._data, root)
        self._author = author
        self._date = moment.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        self._id_iterator = _free_numbers(_ids(root))
        self.own_id_set: set[str] = set()
        self.comment_list: list[tuple[str, str]] = []
        comments = word.package.related("comments")
        self._comment_iterator = _free_numbers(set() if comments is None else _ids(comments))
        # per run: the changes in it; per change: the start and end of a comment about it
        self._hunk_dict: dict[int, list[Hunk]] = defaultdict(list)
        self._open_dict: dict[Hunk, str] = {}
        self._close_dict: dict[Hunk, str] = {}
        # per child of a paragraph: what goes in front of and behind it
        self._before_dict: dict[int, str] = defaultdict(str)
        self._after_dict: dict[int, str] = defaultdict(str)
        self._element_dict: dict[int, tuple[Element, WordParagraph]] = {}

    # ---------- pieces of XML ----------

    def _mark(self, name: str) -> str:
        """Return the start of a tracked change with a new id."""
        number = next(self._id_iterator)
        self.own_id_set.add(number)
        p = self._prefix
        return (
            f'<{p}:{name} {p}:id="{number}" {p}:author={quoteattr(self._author)} '
            f'{p}:date="{self._date}"'
        )

    def _bytes(self, element: Element) -> str:
        return self._data[element.start : element.end].decode("utf-8")

    def _format(self, run: Element | None) -> str:
        """Return the format of a run for new text, without changes that belong to somebody else."""
        properties = None if run is None else run.find(f"{W}rPr")
        inner = "".join(
            self._bytes(child) for child in properties or () if child.tag not in FOREIGN_TAG_SET
        )
        return f"<{self._prefix}:rPr>{inner}</{self._prefix}:rPr>" if inner else ""

    def _text_run(self, text: str, run_format: str) -> str:
        """Return a run with new text; a line end in it becomes a line break."""
        p = self._prefix
        part_list = []
        for piece in re.split(r"(\n|\t)", text):
            if piece in ("\n", "\t"):
                part_list.append(f"<{p}:{'br' if piece == chr(10) else 'tab'}/>")
            elif piece:
                part_list.append(f'<{p}:t xml:space="preserve">{escape(piece)}</{p}:t>')
        return f"<{p}:r>{run_format}{''.join(part_list)}</{p}:r>"

    def _inserted(self, text: str, run: Element | None) -> str:
        return f"{self._mark('ins')}>{self._text_run(text, self._format(run))}</{self._prefix}:ins>"

    # ---------- comments ----------

    def _comment(self, text: str) -> tuple[str, str]:
        """Add a comment and return what goes in front of and behind the text it is about."""
        number, p = next(self._comment_iterator), self._prefix
        self.comment_list.append((number, text))
        return (
            f'<{p}:commentRangeStart {p}:id="{number}"/>',
            f'<{p}:commentRangeEnd {p}:id="{number}"/>'
            f'<{p}:r><{p}:commentReference {p}:id="{number}"/></{p}:r>',
        )

    def _anchor(self, text: str, first: tuple[int, int], last: tuple[int, int]) -> None:
        """Put a comment around everything from one range of the text to another."""
        before, after = self._comment(text)
        for position, end, target, xml in (
            (*first, self._before_dict, before),
            (*last, self._after_dict, after),
        ):
            paragraph = paragraph_at(self._word, position)
            fragment_list = _touched(paragraph, position, end)
            element = fragment_list[0 if xml is before else -1].run
            while element.parent is not None and element.parent is not paragraph.element:
                element = element.parent
            element = _around_field(paragraph.element, element, o_start=xml is before)
            self._element_dict[id(element)] = (element, paragraph)
            # a second comment starts outside of the first one and ends outside of it
            target[id(element)] = (
                xml + target[id(element)] if xml is before else target[id(element)] + xml
            )

    # ---------- edits ----------

    def replace(self, item: NamedEdit) -> bool:
        """Add an edit and return whether it became a tracked change."""
        edit = item.edit
        if not is_trackable(self._word, edit):
            kind = "new paragraph" if edit.o_paragraph else "text"
            self._anchor(
                f"{item.name}\nProposed {kind}: {edit.text}",
                (edit.start, edit.end),
                (max(edit.start, edit.end - 1), edit.end),
            )
            return False
        hunk_list = _hunks(self._word, edit)
        for hunk in hunk_list:
            paragraph = paragraph_at(self._word, hunk.start)
            for fragment in _touched(paragraph, hunk.start, hunk.end):
                self._element_dict[id(fragment.run)] = (fragment.run, paragraph)
                if hunk not in self._hunk_dict[id(fragment.run)]:
                    self._hunk_dict[id(fragment.run)].append(hunk)
        self._open_dict[hunk_list[0]], self._close_dict[hunk_list[-1]] = self._comment(item.name)
        return True

    def add_paragraph(self, item: NamedEdit) -> tuple[int, str]:
        """Return the place and the XML of new paragraphs."""
        p = self._prefix
        paragraph = paragraph_at(self._word, item.edit.start)
        properties = paragraph.element.find(f"{W}pPr")
        kept = "".join(
            self._bytes(child) for child in properties or () if child.tag not in FOREIGN_TAG_SET
        )
        run = paragraph.fragment_list[-1].run
        inner = self._format(run).removeprefix(f"<{p}:rPr>").removesuffix(f"</{p}:rPr>")
        before, after = self._comment(item.name)
        xml = ""
        line_list = _lines(item.edit.text)
        for number, line in enumerate(line_list):
            xml += (
                f"<{p}:p><{p}:pPr>{kept}<{p}:rPr>{self._mark('ins')}/>{inner}</{p}:rPr></{p}:pPr>"
                f"{before if number == 0 else ''}{self._inserted(line, run)}"
                f"{after if number == len(line_list) - 1 else ''}</{p}:p>"
            )
        return _behind(self._word, item.edit).element.end, xml

    def _new_words(self, hunk: Hunk, run: Element) -> str:
        """Return the new words of a change, inside of a comment that starts or ends with it."""
        before = self._open_dict.get(hunk, "") if hunk.start == hunk.end else ""
        words = self._inserted(hunk.text, run) if hunk.text else ""
        return before + words + self._close_dict.get(hunk, "")

    def _cut(self, run: Element, paragraph: WordParagraph) -> str:
        """Return a run with its changes: kept, deleted, and inserted pieces in order."""
        p, hunk_list = self._prefix, self._hunk_dict[id(run)]
        range_dict = {
            id(fragment.element): (first, last)
            for first, last, fragment in _ranges(paragraph)
            if fragment.run is run
        }
        # (kind, xml): the xml of neighbours of one kind goes into one run
        piece_list: list[tuple[str, str]] = []
        for child in run:
            if child.tag == f"{W}rPr":
                continue
            if id(child) not in range_dict:
                kind = piece_list[-1][0] if piece_list and piece_list[-1][0] != "ins" else "kept"
                piece_list.append((kind, self._bytes(child)))
                continue
            first, last = range_dict[id(child)]
            for hunk in hunk_list:
                if hunk.start == hunk.end == first == paragraph.start:
                    piece_list.append(("ins", self._new_words(hunk, run)))
            edge_set = {edge for hunk in hunk_list for edge in (hunk.start, hunk.end)}
            edge_list = [first, *sorted(edge for edge in edge_set if first < edge < last), last]
            for start, end in zip(edge_list, edge_list[1:], strict=False):
                o_deleted = any(hunk.start <= start and end <= hunk.end for hunk in hunk_list)
                for hunk in hunk_list:
                    if hunk.start == start < hunk.end and hunk in self._open_dict:
                        piece_list.append(("ins", self._open_dict[hunk]))
                xml = (
                    self._text(child, start - first, end - first, o_deleted)
                    if child.tag == f"{W}t"
                    else self._bytes(child)
                )
                piece_list.append(("del" if o_deleted else "kept", xml))
                for hunk in hunk_list:
                    if hunk.end == end:
                        piece_list.append(("ins", self._new_words(hunk, run)))
        opening = self._data[run.start : run.inner].decode("utf-8")
        properties = run.find(f"{W}rPr")
        opening += "" if properties is None else self._bytes(properties)
        xml = ""
        index = 0
        while index < len(piece_list):
            kind = piece_list[index][0]
            content = ""
            while index < len(piece_list) and piece_list[index][0] == kind:
                content += piece_list[index][1]
                index += 1
            if kind == "ins":
                xml += content
            elif kind == "kept":
                xml += f"{opening}{content}</{p}:r>"
            else:
                xml += f"{self._mark('del')}>{opening}{content}</{p}:r></{p}:del>"
        return xml

    def _emptied(self) -> list[tuple[int, int, str]]:
        """
        Return the marks that delete the ends of paragraphs without any words left.

        Without them, an empty line with a number would stay. A paragraph in front of a table, at
        the end of a cell, or at the end of a section keeps its end, because Word needs it.
        """
        hunk_dict: dict[int, list[Hunk]] = defaultdict(list)
        paragraph_dict = {}
        for key, hunk_list in self._hunk_dict.items():
            paragraph = self._element_dict[key][1]
            paragraph_dict[paragraph.start] = paragraph
            hunk_dict[paragraph.start] += [
                h for h in hunk_list if h not in hunk_dict[paragraph.start]
            ]
        splice_list = []
        for start, paragraph in paragraph_dict.items():
            element = paragraph.element
            siblings = element.parent.children if element.parent is not None else []
            place = next(i for i, child in enumerate(siblings) if child is element)
            o_followed = place + 1 < len(siblings) and siblings[place + 1].tag == element.tag
            if o_followed and not _content(paragraph, hunk_dict[start]).strip():
                splice = self._without_end(element)
                splice_list += [splice] if splice else []
        return splice_list

    def _without_end(self, element: Element) -> tuple[int, int, str] | None:
        """Return the change that deletes the end of a paragraph, or None if it has another one."""
        p = self._prefix
        properties = element.find(f"{W}pPr")
        if properties is None:
            xml = f"<{p}:pPr><{p}:rPr>{self._mark('del')}/></{p}:rPr></{p}:pPr>"
            return element.inner, element.inner, xml
        text_format = properties.find(f"{W}rPr")
        tag_set = {child.tag for child in (*properties, *(text_format or ()))}
        if tag_set & {f"{W}{name}" for name in ("sectPr", "ins", "del", "moveFrom", "moveTo")}:
            return None
        if (
            text_format is not None
            and self._data[text_format.inner - 2 : text_format.inner] != b"/>"
        ):
            return text_format.inner, text_format.inner, f"{self._mark('del')}/>"
        xml = f"<{p}:rPr>{self._mark('del')}/></{p}:rPr>"
        if text_format is not None:
            return text_format.start, text_format.end, xml
        if self._data[properties.inner - 2 : properties.inner] == b"/>":
            return properties.start, properties.end, f"<{p}:pPr>{xml}</{p}:pPr>"
        last = [child for child in properties if child.tag != f"{W}pPrChange"]
        place = last[-1].end if last else properties.inner
        return place, place, xml

    def _text(self, element: Element, start: int, end: int, o_deleted: bool) -> str:
        """Return a part of a text element; Word ignores space at its ends that is not preserved."""
        name = f"{self._prefix}:{'delText' if o_deleted else 't'}"
        text = element.text
        o_preserved = element.get(SPACE_ATTRIBUTE) == "preserve"
        first = 0 if o_preserved else len(text) - len(text.lstrip())
        last = len(text) if o_preserved else len(text.rstrip())
        xml = ""
        for part_start, part_end, attribute in (
            (start, min(end, first), ""),
            (max(start, first), min(end, last), ' xml:space="preserve"'),
            (max(start, last, first), end, ""),
        ):
            if part_start < part_end:
                xml += f"<{name}{attribute}>{escape(text[part_start:part_end])}</{name}>"
        return xml

    def result(self, added_list: list[tuple[int, str]]) -> bytes:
        """Return the main part with all changes."""
        # what is applied first stands last, so new paragraphs at one place keep their order
        splice_list = [(place, place, xml) for place, xml in reversed(added_list)]
        splice_list += self._emptied()
        for key, (element, paragraph) in self._element_dict.items():
            o_cut = key in self._hunk_dict
            xml = self._cut(element, paragraph) if o_cut else self._bytes(element)
            xml = self._before_dict[key] + xml + self._after_dict[key]
            splice_list.append((element.start, element.end, xml))
        data = self._data
        for start, end, xml in sorted(splice_list, key=lambda item: item[:2], reverse=True):
            data = data[:start] + xml.encode("utf-8") + data[end:]
        return data

    # ---------- comments part ----------

    def comments_xml(self, prefix: str) -> str:
        """Return the new comments for the comments part."""
        initials = "".join(word[0] for word in self._author.split())[:4].upper()
        p, xml = prefix, ""
        for number, text in self.comment_list:
            paragraphs = "".join(
                f'<{p}:p><{p}:r><{p}:t xml:space="preserve">{escape(line)}</{p}:t></{p}:r></{p}:p>'
                for line in NOT_XML_PATTERN.sub("", text).split("\n")
            )
            xml += (
                f'<{p}:comment {p}:id="{number}" {p}:author={quoteattr(self._author)} '
                f'{p}:date="{self._date}" {p}:initials={quoteattr(initials)}>'
                f"{paragraphs}</{p}:comment>"
            )
        return xml


# ============= Parts of the file =============


def _ids(root: Element) -> set[str]:
    """Return every id in a part."""
    id_set, stack = set(), [root]
    while stack:
        element = stack.pop()
        id_set.add(element.get(f"{W}id") or "")
        stack.extend(element.children)
    return id_set


def _free_numbers(used_set: set[str]) -> Iterator[str]:
    """Yield unused ids from 1 upwards; behind a very large id, Word would refuse the next one."""
    return (number for number in map(str, itertools.count(1)) if number not in used_set)


def _prefix_of(data: bytes, element: Element) -> str:
    """Return the prefix with which a file writes the names of an element's namespace."""
    name = re.match(rb"</?([\w.-]+):", data[element.start : element.start + 80])
    if name is None or ENCODING_PATTERN.match(data.removeprefix(b"\xef\xbb\xbf")):
        raise UnwritableError
    return name.group(1).decode("ascii")


def _append(data: bytes, xml: str) -> bytes:
    """Return a part with more XML at the end of its root element."""
    root = parse_xml(data)
    if data[root.inner - 2 : root.inner] == b"/>":
        name = re.match(rb"<([\w.:-]+)", data[root.start :])
        assert name is not None
        closed = data[root.start : root.inner - 2] + b">" + xml.encode("utf-8")
        return data[: root.start] + closed + b"</" + name.group(1) + b">" + data[root.end :]
    place = data.rindex(b"</", 0, root.end)
    return data[:place] + xml.encode("utf-8") + data[place:]


def _with_comments(word: WordFile, writer: _Writer) -> dict[str, bytes]:
    """Return the parts that change when the file gets comments."""
    package = word.package
    name = package.target(package.main, "comments")
    data = package.read(name) if name else None
    if name and data:
        prefix = _prefix_of(data, parse_xml(data))
        return {name: _append(data, writer.comments_xml(prefix))}
    folder, main_name = posixpath.split(package.main)
    name = posixpath.join(folder, "comments.xml")
    if name in package.names():
        raise UnwritableError
    relations_name = posixpath.join(folder, "_rels", f"{main_name}.rels")
    relations = package.read(relations_name) or (
        b'<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Relationships xmlns='
        b'"http://schemas.openxmlformats.org/package/2006/relationships"></Relationships>'
    )
    types = package.read(CONTENT_TYPES)
    if types is None:
        raise UnwritableError
    return {
        name: (
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n'
            f'<w:comments xmlns:w="{W_NAMESPACE}">{writer.comments_xml("w")}</w:comments>'
        ).encode(),
        relations_name: _append(
            relations,
            f'<Relationship xmlns="http://schemas.openxmlformats.org/package/2006/relationships" '
            f'Id="{_free_id(relations)}" Type="{OFFICE_RELATIONSHIP}/comments" '
            'Target="comments.xml"/>',
        ),
        CONTENT_TYPES: _append(
            types,
            '<Override xmlns="http://schemas.openxmlformats.org/package/2006/content-types" '
            f'PartName="/{name}" ContentType="{COMMENTS_TYPE}"/>',
        ),
    }


def _free_id(relations: bytes) -> str:
    """Return a relationship id that a part does not use yet."""
    used_set = {child.get("Id") for child in parse_xml(relations)}
    return next(name for n in range(1, len(used_set) + 2) if (name := f"rId{n}") not in used_set)


# ============= Entry point =============


def changed_text(word: WordFile, edit_list: Sequence[Edit]) -> str:
    """Return the text that the file has after the edits; a paragraph without words disappears."""
    hunk_dict: dict[int, list[Hunk]] = defaultdict(list)
    added_dict: dict[int, list[str]] = defaultdict(list)
    for edit in edit_list:
        if edit.o_paragraph:
            added_dict[_behind(word, edit).start] += _lines(edit.text)
            continue
        for hunk in _hunks(word, edit):
            hunk_dict[paragraph_at(word, hunk.start).start].append(hunk)
    part_list: list[str] = []
    for paragraph in word.paragraph_list:
        content = _content(paragraph, hunk_dict[paragraph.start])
        part_list += ([content] if content.strip() else []) + added_dict[paragraph.start]
    return PARAGRAPH_BREAK.join(part_list)


def check_writable(word: WordFile) -> None:
    """Raise `UnwritableError` when a file cannot take changes at all."""
    if any(name.startswith(SIGNATURE_FOLDER) for name in word.package.names()):
        raise UnwritableError(
            "This Word file has a digital signature, and a change would break it."
        )
    data = word.package.read(word.package.main) or b""
    _prefix_of(data, parse_xml(data))


def write_changes(
    data: bytes, item_list: Sequence[NamedEdit], author: str, moment: datetime
) -> WrittenFile:
    """
    Return a Word file with the edits as tracked changes.

    Parameters
    ----------
    data : bytes
        The original file.
    item_list : sequence of NamedEdit
        Edits that do not overlap, with ranges of the text that `open_word` reads.
    author : str
        Name on the changes and comments.
    moment : datetime
        Date on them. The same arguments give the same bytes.

    Raises
    ------
    UnreadableError
        If the file is no readable Word file.
    UnwritableError
        If the file cannot take changes.
    RuntimeError
        If two edits overlap, or undoing the changes does not give the original text. The file is
        then not returned.
    """
    word = open_word(data)
    check_writable(word)
    writer = _Writer(word, author, moment)
    item_list = [replace(item, edit=_clean(item.edit)) for item in item_list]
    if any(one.edit.overlaps(two.edit) for one, two in itertools.combinations(item_list, 2)):
        raise RuntimeError("two edits of the Word file overlap")
    tracked_list: list[Edit] = []
    added_list: list[tuple[int, str]] = []
    changed_list = [
        item
        for item in item_list
        if item.edit.o_paragraph
        or item.edit.text != word.document.text[item.edit.start : item.edit.end]
    ]
    for item in changed_list:
        if item.edit.o_paragraph and is_trackable(word, item.edit):
            added_list.append(writer.add_paragraph(item))
            tracked_list.append(item.edit)
        elif writer.replace(item):
            tracked_list.append(item.edit)
    part_dict = {word.package.main: writer.result(added_list)}
    if writer.comment_list:
        part_dict |= _with_comments(word, writer)
    result = word.package.with_parts(part_dict)
    before = open_word(result, frozenset(writer.own_id_set)).document.text
    after = open_word(result).document.text
    if before != word.document.text or after != changed_text(word, tracked_list):
        raise RuntimeError("the changes in the Word file cannot be undone")
    return WrittenFile(result, len(tracked_list), len(changed_list) - len(tracked_list))
