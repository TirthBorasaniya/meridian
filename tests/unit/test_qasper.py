"""Unit tests for turning QASPER records into papers and labeled questions."""

import io
import json
import tarfile

import pytest

from meridian.common.config import file_sha256
from meridian.eval.qasper import (
    ArchiveConfig,
    build_paper,
    build_split,
    fetch_archive,
    load_split,
)

pytestmark = pytest.mark.unit

METHOD = "We fine-tune the encoder on question pairs."
DATA = "We use two corpora, SQuAD and TriviaQA."
RESULT = "Accuracy rises by four points."


def _answer(evidence: list[str], unanswerable: bool = False) -> dict:
    return {"answer": {"unanswerable": unanswerable, "evidence": evidence}}


def _record(qas: list[dict]) -> dict:
    return {
        "title": "A paper",
        "abstract": "We study question answering.",
        "full_text": [
            {"section_name": "Method ::: Encoder", "paragraphs": [METHOD, ""]},
            {"section_name": None, "paragraphs": [DATA, RESULT, METHOD]},
        ],
        "qas": qas,
    }


def _question(qid: str, *answers: dict) -> dict:
    return {"question_id": qid, "question": f"{qid}?", "answers": list(answers)}


def test_paragraph_ranges_index_the_paper_text():
    meta, paper, span_dict = build_paper("1901.00001", _record([]))
    assert meta.arxiv_id == "1901.00001"
    for paragraph, (start, end) in span_dict.items():
        assert paper.text[start:end] == paragraph
    assert set(span_dict) == {"We study question answering.", METHOD, DATA, RESULT}
    # a paragraph that occurs twice keeps its first place
    assert span_dict[METHOD][0] < span_dict[DATA][0]


def test_sections_cover_the_text_without_gaps():
    _meta, paper, _spans = build_paper("1901.00001", _record([]))
    assert [section.title for section in paper.section_list] == [
        "Abstract",
        "Method / Encoder",
        "Untitled",
    ]
    boundary_list = [(section.char_start, section.char_end) for section in paper.section_list]
    assert boundary_list[0][0] == 0
    assert boundary_list[-1][1] == len(paper.text)
    end_list = [end for _start, end in boundary_list]
    assert [start for start, _end in boundary_list[1:]] == end_list[:-1]


def test_every_annotator_keeps_the_passages_they_marked():
    record = _record([_question("q1", _answer([DATA, DATA]), _answer([RESULT, METHOD]))])
    split = build_split({"1901.00001": record})
    _meta, paper = split.paper_list[0]
    text_list = [
        [paper.text[span.start : span.end] for span in span_list]
        for span_list in split.question_list[0].evidence_list
    ]
    assert text_list == [[DATA], [RESULT, METHOD]]


def test_questions_without_a_marked_paragraph_are_counted_and_left_out():
    record = _record(
        [
            _question("text", _answer([DATA])),
            _question("one says no answer", _answer([], unanswerable=True), _answer([RESULT])),
            _question("no answer", _answer([], unanswerable=True)),
            _question("table only", _answer(["FLOAT SELECTED: Table 1: Results."])),
            _question("section title only", _answer(["Datasets"])),
        ]
    )
    split = build_split({"1901.00001": record})
    assert [item.qid for item in split.question_list] == ["text", "one says no answer"]
    assert split.count_dict == {
        "papers": 1,
        "questions": 5,
        "used": 2,
        "unanswerable": 1,
        "no_text_evidence": 2,
    }


@pytest.fixture
def archive(tmp_path) -> ArchiveConfig:
    """Write a small archive where `fetch_archive` looks for it, so nothing is downloaded."""
    body = json.dumps({"1901.00001": _record([_question("q1", _answer([DATA]))])}).encode()
    path = tmp_path / "small.tgz"
    with tarfile.open(path, "w:gz") as tar:
        entry = tarfile.TarInfo("dev.json")
        entry.size = len(body)
        tar.addfile(entry, io.BytesIO(body))
    return ArchiveConfig(
        url="https://example.org/small.tgz", sha256=file_sha256(path), member="dev.json"
    )


def test_a_split_loads_from_its_archive(archive, tmp_path):
    split = load_split(archive, tmp_path)
    assert split.count_dict["used"] == 1


def test_an_archive_with_other_content_is_refused(archive, tmp_path):
    changed = archive.model_copy(update={"sha256": "0" * 64})
    with pytest.raises(ValueError, match="expected 0000"):
        fetch_archive(changed, tmp_path)
