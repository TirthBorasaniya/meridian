"""Unit tests for reading contracts: exact places, automatic numbers, sections, what is left out,
and files that cannot be read."""

import io
import zipfile

import pytest

from meridian.contracts.document import UnreadableError, join_lines, read_contract
from meridian.contracts.word_numbers import format_number
from tests.contract_files import MC_NS, level, numbered, paragraph, pdf_file, word_file

pytestmark = pytest.mark.unit


def read(data: bytes):
    return read_contract(data, max_characters=100_000, max_pages=20)


def shown(document) -> list[tuple[str, str]]:
    """Return the section and the text of every paragraph."""
    return [(item.section, document.text[item.start : item.end]) for item in document.paragraphs]


def test_every_paragraph_is_a_range_of_the_text():
    document = read(word_file(paragraph("First  part.") + paragraph("") + paragraph(" Second. ")))
    assert document.text == "First  part.\n\n Second. "
    assert shown(document) == [("", "First  part."), ("", "Second.")]
    assert document.paragraph_at(3) == document.paragraphs[0]
    assert document.where(document.text.index("Second")) == "Paragraph 2"


def test_automatic_numbers_are_counted_and_kept_out_of_the_text():
    body = (
        numbered("Term", 0)
        + numbered("Start.", 1)
        + numbered("Renewal.", 1)
        + numbered("one", 2)
        + numbered("two", 2)
        + numbered("Law", 0)
        + numbered("Choice.", 1)
        + numbered("item", 2)
    )
    document = read(word_file(body))
    assert [item.label for item in document.paragraphs] == [
        "1.", "1.1", "1.2", "(a)", "(b)", "2.", "2.1", "(a)",
    ]  # fmt: skip
    assert [item.section for item in document.paragraphs][3:] == [
        "Section 1.2(a)", "Section 1.2(b)", "Section 2", "Section 2.1", "Section 2.1(a)",
    ]  # fmt: skip
    assert "1.2" not in document.text


def test_a_restarted_list_restarts_only_the_level_it_uses():
    body = numbered("Term", 0) + numbered("x", 1) + numbered("one", 2) + numbered("again", 2, 2)
    document = read(word_file(body + numbered("Law", 0)))
    assert [item.label for item in document.paragraphs] == ["1.", "1.1", "(a)", "(a)", "2."]


def test_numbers_that_come_from_a_style():
    numbering = (
        '<w:abstractNum w:abstractNumId="3">'
        + level(0, "upperRoman", "Article %1", '<w:pStyle w:val="Head"/>')
        + level(1, "decimal", "%1.%2", "<w:isLgl/>")
        + '</w:abstractNum><w:num w:numId="4"><w:abstractNumId w:val="3"/></w:num>'
    )
    styles = (
        '<w:style w:type="paragraph" w:styleId="Head">'
        '<w:pPr><w:numPr><w:numId w:val="4"/></w:numPr></w:pPr></w:style>'
        '<w:style w:type="paragraph" w:styleId="Sub"><w:basedOn w:val="Head"/>'
        '<w:pPr><w:numPr><w:ilvl w:val="1"/></w:numPr></w:pPr></w:style>'
    )
    head, sub = '<w:pStyle w:val="Head"/>', '<w:pStyle w:val="Sub"/>'
    off = sub + '<w:numPr><w:numId w:val="0"/></w:numPr>'
    body = paragraph("A", head) + paragraph("B", head) + paragraph("c", sub) + paragraph("d", off)
    document = read(word_file(body, numbering, styles))
    assert [item.label for item in document.paragraphs] == ["Article I", "Article II", "2.1", ""]
    assert document.where(document.paragraphs[3].start) == "Under Section 2.1"


def test_typed_numbers_items_and_attachments_name_the_section():
    line_list = [
        "Agreement",
        "ARTICLE IV: Term",
        "12.3 Notices. In writing.",
        "(b) by courier",
        "All notices are in English.",
        "30 days is a deadline and no number.",
        "Exhibit A",
        "1. Fees",
    ]
    document = read(word_file("".join(paragraph(line) for line in line_list)))
    assert [item.section for item in document.paragraphs] == [
        "", "Article IV", "Section 12.3", "Section 12.3(b)", "Section 12.3", "Section 12.3",
        "Exhibit A", "Exhibit A, Section 1",
    ]  # fmt: skip
    assert document.where(document.text.index("All notices")) == "Under Section 12.3"
    assert document.where(document.text.index("by courier")) == "Section 12.3(b)"


@pytest.mark.parametrize(
    ("number", "number_format", "expected"),
    [(28, "lowerLetter", "bb"), (4, "upperRoman", "IV"), (3, "decimalZero", "03"), (2, "none", "")],
)
def test_number_formats(number, number_format, expected):
    assert format_number(number, number_format) == expected


def test_tracked_changes_are_accepted_and_what_is_left_out_is_reported():
    run = "<w:r><w:t>{}</w:t></w:r>".format
    hidden = "<w:r><w:rPr><w:vanish/></w:rPr><w:t>secret</w:t></w:r>"
    box = (
        f"<w:r><mc:AlternateContent xmlns:mc='{MC_NS}'><w:t>boxed</w:t></mc:AlternateContent></w:r>"
    )
    body = (
        f"<w:p>{run('Law of ')}<w:del>{'<w:r><w:delText>Texas</w:delText></w:r>'}</w:del>"
        f"<w:ins>{run('Delaware')}</w:ins>{hidden}<w:r><w:footnoteReference/></w:r>{box}</w:p>"
        "<w:tbl><w:tr><w:tc><w:p><w:r><w:t>Fee</w:t><w:tab/><w:t>10</w:t><w:noBreakHyphen/>"
        "<w:t>20</w:t></w:r></w:p></w:tc></w:tr></w:tbl>"
        f"<w:sdt><w:sdtContent><w:p><w:hyperlink>{run('Annex')}</w:hyperlink></w:p></w:sdtContent></w:sdt>"
    )
    document = read(word_file(body))
    assert document.text == "Law of Delaware\n\nFee\t10-20\n\nAnnex"
    assert [notice.split(".")[0] for notice in document.notices] == [
        "This file has tracked changes (2)",
        "This file has hidden text",
        "This file has footnotes",
        "This file has text boxes or drawings",
    ]


def test_the_main_part_can_have_another_name():
    assert read(word_file(paragraph("Text"), main="word/document2.xml")).text == "Text"


RUNNING = "This Agreement is governed by the laws of the State of Oklahoma without regard to its"


@pytest.mark.parametrize(
    ("line_list", "paragraph_count"),
    [
        # a gap in the middle of a sentence is no new paragraph
        ([RUNNING, "", "", "conflict of laws rules."], 1),
        ([RUNNING, "", "", "Choice of Law rules."], 1),
        ([f"{RUNNING}.", "", "", "Conflicts are rare."], 2),
        ([f"{RUNNING}; or", "", "", "another rule."], 2),
        # a new item, the number of the page, and the text under a heading start anew
        ([RUNNING, "", "", "(b) another rule."], 2),
        ([RUNNING, "", "", "E - 5"], 2),
        (
            [
                "ERRORS AND OMISSIONS, FIDELITY, AND CRIME INSURANCE OF THE AGENCY",
                "",
                "",
                "The text.",
            ],
            2,
        ),
        # a short line without a point is a heading or a cell
        (["Governing law", "", "", "This is the text."], 2),
        ([RUNNING, "", "", "Governing law", "", "", "This is the text."], 2),
    ],
)
def test_a_printed_paragraph_goes_on_behind_a_gap(line_list, paragraph_count):
    document = read(pdf_file([line_list]))
    assert len(document.paragraphs) == paragraph_count
    assert document.text.split() == " ".join(line_list).split()


def test_a_pdf_keeps_the_page_of_every_paragraph():
    document = read(pdf_file([["Term. One year", "from the start."], ["Governing law."]]))
    assert document.kind == "pdf"
    assert [item.page for item in document.paragraphs][-1] == 2
    assert document.where(document.text.index("Governing")) == "Page 2"
    # the lines of a paragraph are joined, as in the text that the clause model learned from
    assert document.text == "Term. One year from the start.\n\nGoverning law."


def test_every_kind_of_space_becomes_a_plain_one_in_the_same_place():
    text = "Law\u00a0of\u2003the\u202fState\u3000of Ohio"
    document = read(word_file(paragraph(text)))
    assert document.text == "Law of the State of Ohio"
    # places stay what they are in the file
    assert document.text.index("Ohio") == text.index("Ohio")
    pdf = read(pdf_file([["Law\\240of\\240Ohio"]]))
    assert pdf.text == "Law of Ohio"


def test_lines_without_a_gap_are_one_paragraph():
    document = read(pdf_file([["Term.", "One year.", "", "", "Law."]]))
    assert [text for _, text in shown(document)] == ["Term. One year.", "Law."]


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ("  a  first \n   line\n", "a first line"),
        ("the non-\ncompete", "the non-compete"),
        ("a term -\none year", "a term - one year"),
        ("a\u00a0b\0\ud800", "a b"),
        (" \n \t\n", ""),
    ],
)
def test_a_printed_line_end_is_no_line_end(block, expected):
    assert join_lines(block) == expected


def _broken_archive() -> bytes:
    data = bytearray(word_file(paragraph("Text " * 500)))
    start = data.index(b"word/document.xml") + 40
    data[start : start + 60] = b"\0" * 60
    return bytes(data)


def _without_document() -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("other.txt", "x")
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("data", "reason"),
    [
        (b"just text", "not a Word file"),
        (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1 old", "old Word file"),
        (b"PK\x03\x04 broken", "damaged"),
        (_broken_archive(), "damaged"),
        (_without_document(), "not a Word document"),
        (word_file(paragraph("  ")), "no text"),
        (word_file(paragraph("long " * 30_000)), "The limit is 100,000"),
        (word_file("<w:p></w:q>"), "damaged"),
        (b"%PDF-1.4 broken", "damaged"),
        (pdf_file([[]]), "may be a scan"),
        (pdf_file([["x"]] * 21), "more than 20 pages"),
    ],
)
def test_files_that_cannot_be_read_say_why(data, reason):
    with pytest.raises(UnreadableError, match=reason):
        read(data)


def test_a_document_type_is_refused():
    bomb = '<!DOCTYPE x [<!ENTITY a "aaaa">]><w:document/>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", bomb)
    with pytest.raises(UnreadableError, match="damaged"):
        read(buffer.getvalue())


def test_a_part_that_unpacks_to_too_much_is_refused(monkeypatch):
    monkeypatch.setattr("meridian.contracts.word.MAX_PART_BYTES", 2_000)
    with pytest.raises(UnreadableError, match="too large"):
        read(word_file(paragraph("a" * 5_000)))
