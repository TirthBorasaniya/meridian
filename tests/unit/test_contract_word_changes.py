"""Unit tests for edits as tracked changes in a Word file. The result is read with the XML parser of
the standard library here, so that a mistake in the reader of contracts cannot hide one in the
writer."""

import io
import random
import re
import zipfile
from datetime import UTC, datetime
from xml.etree import ElementTree

import pytest

from meridian.contracts import word_changes
from meridian.contracts.edits import Edit, Hunk, changed_words, segments_of
from meridian.contracts.word import open_word
from meridian.contracts.word_changes import (
    NamedEdit,
    UnwritableError,
    changed_text,
    is_trackable,
    write_changes,
)
from tests.contract_files import W_NS, numbered, paragraph, word_file

pytestmark = pytest.mark.unit

W = f"{{{W_NS}}}"
MOMENT = datetime(2026, 12, 29, 9, 30, tzinfo=UTC)
FOREIGN = 'w:id="1" w:author="Other Side" w:date="2026-01-01T00:00:00Z"'


def run(text: str, properties: str = "") -> str:
    return f'<w:r>{properties}<w:t xml:space="preserve">{text}</w:t></w:r>'


def replaced(data: bytes, *pair_list: tuple[str, str]) -> word_changes.WrittenFile:
    """Return the file after replacing texts that stand in it once."""
    text = open_word(data).document.text
    item_list = []
    for old, new in pair_list:
        assert text.count(old) == 1
        start = text.index(old)
        item_list.append(NamedEdit(Edit(start, start + len(old), new), "Governing law"))
    return write_changes(data, item_list, "Ana Reviewer", MOMENT)


def added(data: bytes, text: str, after: str) -> word_changes.WrittenFile:
    """Return the file with new paragraphs after the one that ends with `after`."""
    end = open_word(data).document.text.index(after) + len(after)
    item = NamedEdit(Edit(end, end, text, o_paragraph=True), "Missing clause")
    return write_changes(data, [item], "Ana Reviewer", MOMENT)


def part(data: bytes, name: str = "word/document.xml") -> str:
    return zipfile.ZipFile(io.BytesIO(data)).read(name).decode()


def body_of(data: bytes) -> ElementTree.Element:
    body = ElementTree.fromstring(part(data)).find(f"{W}body")
    assert body is not None
    return body


def reading(data: bytes, o_accepted: bool) -> list[str]:
    """Return the paragraphs with all changes accepted or all of them rejected."""
    left_out = f"{W}del" if o_accepted else f"{W}ins"

    def text_of(element: ElementTree.Element) -> str:
        shown = {f"{W}t": element.text or "", f"{W}delText": element.text or "", f"{W}br": "\n"}
        inner = "".join(text_of(child) for child in element if child.tag != left_out)
        return shown.get(element.tag, "") + inner

    line_list = []
    for item in body_of(data).iter(f"{W}p"):
        o_gone = item.find(f"{W}pPr/{W}rPr/{left_out}") is not None
        if not o_gone or text_of(item):
            line_list.append(text_of(item))
    return line_list


# ============= Changed words =============


@pytest.mark.parametrize(
    ("old", "new", "expected"),
    [
        (
            "under the laws of the State of California.",
            "under the laws of the State of Delaware.",
            [("California", "Delaware")],
        ),
        (
            "at least ninety (90) days before the end of the term",
            "at least sixty (60) days before the end of the term",
            [("ninety (90)", "sixty (60)")],
        ),
        # two changes with enough words between them stay apart
        (
            "The Customer may end this Agreement at any time for convenience.",
            "The Buyer may end this Agreement at any time for cause.",
            [("Customer", "Buyer"), ("convenience", "cause")],
        ),
        # one word between two changes is changed along with them
        ("Supplier shall not assign it.", "Supplier may never assign it.", [("shall", "may")]),
        ("Fees are due monthly.", "Neither party is liable for lost profits.", None),
        ("same", "same", []),
    ],
)
def test_an_edit_is_broken_down_to_the_words_that_change(old, new, expected):
    hunk_list = changed_words(old, new)
    if expected is None:
        assert hunk_list == [Hunk(0, len(old), new)]
    elif old.startswith("Supplier"):
        assert [(old[h.start : h.end], h.text) for h in hunk_list] == [("shall not", "may never")]
    else:
        assert [(old[h.start : h.end], h.text) for h in hunk_list] == expected


def test_the_pieces_of_an_edit_give_the_old_and_the_new_text():
    generator = random.Random(3)
    word_list = ["the", "Supplier", "ninety", "(90)", "days,", "(b)", "law.", "of", "Delaware"]
    for _ in range(300):
        old, new = (" ".join(generator.choices(word_list, k=generator.randint(0, 9))) for _ in "ab")
        segment_list = segments_of(old, new)
        assert "".join(item.text for item in segment_list if item.kind != "inserted") == old
        assert "".join(item.text for item in segment_list if item.kind != "deleted") == new


# ============= Tracked changes =============


def test_only_the_changed_words_are_marked_and_the_rest_of_the_file_stays():
    bold = "<w:rPr><w:b/></w:rPr>"
    data = word_file(
        paragraph("Before.")
        + f"<w:p>{run('The laws of ')}{run('the State of California', bold)}{run(' apply.')}</w:p>"
        + paragraph("After.")
    )
    written = replaced(data, ("the State of California", "the State of Delaware"))
    assert (written.tracked, written.commented) == (1, 0)
    body = body_of(written.data)
    (deleted,), (inserted,) = body.findall(f".//{W}del"), body.findall(f".//{W}ins")
    assert [item.text for item in deleted.iter(f"{W}delText")] == ["California"]
    assert [item.text for item in inserted.iter(f"{W}t")] == ["Delaware"]
    for change in (deleted, inserted):
        assert change.get(f"{W}author") == "Ana Reviewer"
        assert change.get(f"{W}date") == "2026-12-29T09:30:00Z"
        # the new word looks like the one that it replaces
        assert change.find(f"{W}r/{W}rPr/{W}b") is not None
    assert reading(written.data, o_accepted=False) == reading(data, o_accepted=False)
    assert reading(written.data, o_accepted=True) == [
        "Before.", "The laws of the State of Delaware apply.", "After.",
    ]  # fmt: skip
    old, new = part(data), part(written.data)
    assert new.startswith(old[: old.index(run("the State of California", bold))])
    assert new.endswith(old[old.index(run(" apply.")) :])
    for name in ("word/numbering.xml", "word/styles.xml", "_rels/.rels"):
        assert part(written.data, name) == part(data, name)


def test_a_change_across_runs_and_marks():
    data = word_file(
        f'<w:p>{run("notice of nine")}<w:proofErr w:type="spellStart"/>{run("ty (90")}'
        f'<w:bookmarkStart w:id="4" w:name="x"/>{run(") days")}<w:bookmarkEnd w:id="4"/></w:p>'
    )
    written = replaced(data, ("ninety (90) days", "sixty (60) days"))
    assert written.tracked == 1
    assert reading(written.data, o_accepted=True) == ["notice of sixty (60) days"]
    assert reading(written.data, o_accepted=False) == ["notice of ninety (90) days"]
    assert part(written.data).count("<w:bookmarkStart") == 1
    # ids of other elements are not used a second time
    id_list = re.findall(r'<w:(?:ins|del|bookmarkStart) w:id="(\d+)"', part(written.data))
    assert len(id_list) == len(set(id_list))


def test_the_same_edits_give_the_same_file():
    data = word_file(paragraph("The laws of California apply."))
    pair = ("California", "Delaware")
    assert replaced(data, pair).data == replaced(data, pair).data


def test_an_open_file_can_be_read_after_it_was_written():
    package = open_word(word_file(paragraph("Fees are due."))).package
    content = package.read(package.main)
    package.with_parts({package.main: b"<longer/>" * 999, "a.xml": b"<a/>"})
    assert package.read(package.main) == content


def test_new_text_can_hold_any_character():
    data = word_file(paragraph("Fees are due now, and late fees apply."))
    written = replaced(data, ("now", '<now> & "then"\nor\x07\u00a0later'))
    assert reading(written.data, o_accepted=True) == [
        'Fees are due <now> & "then"\nor later, and late fees apply.'
    ]


def test_an_edit_without_a_change_is_not_written():
    data = word_file(paragraph("The laws of California apply."))
    written = replaced(data, ("California", "California"))
    assert (written.tracked, written.commented) == (0, 0)
    assert part(written.data) == part(data)


# ============= Paragraphs =============


def test_a_paragraph_without_words_disappears_with_its_number():
    data = word_file(numbered("Term", 0) + numbered("Renewal.", 0) + numbered("Law", 0))
    written = replaced(data, ("Renewal.", ""))
    assert reading(written.data, o_accepted=True) == ["Term", "Law"]
    assert reading(written.data, o_accepted=False) == ["Term", "Renewal.", "Law"]
    assert [item.label for item in open_word(written.data).document.paragraphs] == ["1.", "3."]


@pytest.mark.parametrize("following", ["<w:tbl><w:tr><w:tc>{0}</w:tc></w:tr></w:tbl>", ""])
def test_a_paragraph_that_word_needs_keeps_its_end(following):
    data = word_file(paragraph("Kept.") + paragraph("Gone.") + following.format(paragraph("Cell")))
    written = replaced(data, ("Gone.", ""))
    assert body_of(written.data).find(f".//{W}pPr/{W}rPr/{W}del") is None
    assert reading(written.data, o_accepted=True)[:2] == ["Kept.", ""]


def test_a_new_paragraph_continues_the_numbers():
    data = word_file(numbered("Term", 0) + numbered("Law", 0) + paragraph("Signed by"))
    written = added(data, "Liability. Fees & more.\nSecond.", after="Law")
    assert written.tracked == 1
    assert reading(written.data, o_accepted=False) == ["Term", "Law", "Signed by"]
    document = open_word(written.data).document
    assert [
        (item.label, document.text[item.start : item.end]) for item in document.paragraphs
    ] == [("1.", "Term"), ("2.", "Law"), ("3.", "Liability. Fees & more."), ("4.", "Second."),
          ("", "Signed by")]  # fmt: skip


def test_a_new_paragraph_can_look_like_one_further_up():
    data = word_file(numbered("Term", 0) + numbered("an item", 2) + paragraph("Signed by"))
    text = open_word(data).document.text
    edit = Edit(text.index("Term"), text.index("an item") + 7, "Law", o_paragraph=True)
    written = write_changes(data, [NamedEdit(edit, "Law")], "Ana Reviewer", MOMENT)
    assert [item.label for item in open_word(written.data).document.paragraphs] == [
        "1.", "(a)", "2.", "",
    ]  # fmt: skip


def test_a_new_paragraph_in_a_table_becomes_a_comment():
    data = word_file(
        f"<w:tbl><w:tr><w:tc>{paragraph('Cell')}</w:tc></w:tr></w:tbl>{paragraph('End')}"
    )
    written = added(data, "Liability.", after="Cell")
    assert (written.tracked, written.commented) == (0, 1)
    assert reading(written.data, o_accepted=True) == ["Cell", "End"]
    assert "Proposed new paragraph: Liability." in part(written.data, "word/comments.xml")


# ============= Comments =============


def test_every_change_has_a_comment_with_its_name():
    data = word_file(paragraph("The laws of California apply."))
    written = replaced(data, ("California", "Delaware"))
    comment = ElementTree.fromstring(part(written.data, "word/comments.xml")).find(f"{W}comment")
    assert comment is not None
    assert "".join(comment.itertext()) == "Governing law"
    number = comment.get(f"{W}id")
    xml = part(written.data)
    start, end = (xml.index(f'<w:commentRange{x} w:id="{number}"/>') for x in ("Start", "End"))
    assert start < xml.index("<w:del ") < xml.index("<w:ins ") < end
    assert "comments.xml" in part(written.data, "word/_rels/document.xml.rels")
    assert 'PartName="/word/comments.xml"' in part(written.data, "[Content_Types].xml")


def test_comments_that_are_there_stay():
    old = f'<w:comment w:id="1" w:author="Other Side"><w:p>{run("Please check.")}</w:p></w:comment>'
    data = word_file(paragraph("The laws of California apply."), comments=old)
    written = replaced(data, ("California", "Delaware"))
    xml = part(written.data, "word/comments.xml")
    assert old in xml
    assert re.findall(r'<w:comment w:id="(\d+)"', xml) == ["1", "2"]
    # the part is known to the file already
    assert part(written.data, "[Content_Types].xml") == part(data, "[Content_Types].xml")


@pytest.mark.parametrize(
    "piece",
    [
        f"<w:ins {FOREIGN}>{run('California')}</w:ins>",
        f'<w:hyperlink w:anchor="x">{run("California")}</w:hyperlink>',
        f'<w:fldSimple w:instr=" REF x ">{run("California")}</w:fldSimple>',
        '<w:r><w:fldChar w:fldCharType="begin"/></w:r>'
        + run("California")
        + '<w:r><w:fldChar w:fldCharType="end"/></w:r>',
        run("California", f"<w:rPr><w:b/><w:rPrChange {FOREIGN}><w:rPr/></w:rPrChange></w:rPr>"),
    ],
    ids=["change of somebody else", "link", "field", "long field", "changed format"],
)
def test_an_edit_in_a_place_with_other_marks_becomes_a_comment(piece):
    data = word_file(f"<w:p>{run('The laws of ')}{piece}{run(' apply.')}</w:p>")
    written = replaced(data, ("laws of California", "laws of Delaware"))
    assert (written.tracked, written.commented) == (0, 1)
    assert reading(written.data, o_accepted=True) == reading(data, o_accepted=True)
    assert piece in part(written.data)
    comments = ElementTree.fromstring(part(written.data, "word/comments.xml"))
    assert ["".join(item.itertext()) for item in comments.iter(f"{W}p")] == [
        "Governing law", "Proposed text: laws of Delaware",
    ]  # fmt: skip


def test_an_edit_next_to_a_change_of_somebody_else_is_tracked():
    foreign = f"<w:ins {FOREIGN}>{run('strictly ')}</w:ins>"
    data = word_file(f"<w:p>{run('The laws ')}{foreign}{run('of California apply.')}</w:p>")
    written = replaced(data, ("laws strictly of California", "laws strictly of Delaware"))
    assert (written.tracked, written.commented) == (1, 0)
    assert foreign in part(written.data)
    assert reading(written.data, o_accepted=True) == ["The laws strictly of Delaware apply."]


# ============= Refusals =============


def with_part(data: bytes, name: str, content: bytes) -> bytes:
    """Return the archive with one more part, or with another content of a part."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as old, zipfile.ZipFile(buffer, "w") as new:
        for item in old.namelist():
            if item != name:
                new.writestr(item, old.read(item))
        new.writestr(name, content)
    return buffer.getvalue()


def test_a_file_that_a_change_would_break_is_refused():
    data = word_file(paragraph("The laws of California apply."))
    pair = ("California", "Delaware")
    with pytest.raises(UnwritableError, match="digital signature"):
        replaced(with_part(data, "_xmlsignatures/sig1.xml", b"<x/>"), pair)
    latin = b'<?xml version="1.0" encoding="iso-8859-1"?>' + part(data).encode("latin-1")
    with pytest.raises(UnwritableError, match="cannot take changes"):
        replaced(with_part(data, "word/document.xml", latin), pair)


def test_a_file_whose_changes_cannot_be_undone_is_not_returned(monkeypatch):
    def losing(self, element, start, end, o_deleted):
        return original(self, element, start, end - 1, o_deleted)

    original = word_changes._Writer._text
    monkeypatch.setattr(word_changes._Writer, "_text", losing)
    with pytest.raises(RuntimeError, match="cannot be undone"):
        replaced(word_file(paragraph("The laws of California apply.")), ("California", "Delaware"))


def test_overlapping_edits_are_not_written():
    data = word_file(paragraph("The laws of California apply."))
    with pytest.raises(RuntimeError, match="overlap"):
        replaced(data, ("laws of California", "laws of Ohio"), ("California apply", "Ohio applies"))


def test_the_intended_text_leaves_out_edits_that_are_only_comments():
    data = word_file(
        f"<w:p>{run('The laws of ')}<w:ins {FOREIGN}>{run('Texas')}</w:ins>{run(' apply.')}</w:p>"
        + paragraph("Fees are due.")
    )
    word = open_word(data)
    text = word.document.text
    foreign = Edit(text.index("Texas"), text.index("Texas") + 5, "Delaware")
    own = Edit(text.index("due"), text.index("due") + 3, "payable")
    assert not is_trackable(word, foreign) and is_trackable(word, own)
    assert changed_text(word, [own]) == "The laws of Texas apply.\n\nFees are payable."
