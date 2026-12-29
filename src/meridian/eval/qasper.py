"""QASPER as a retrieval test: questions that people asked about a paper after reading only its
title and abstract, and the paragraphs that other people marked as evidence for the answer.

A paper becomes a `ParsedPaper`, so it goes through the same chunker and index as the corpus. The
marked paragraphs become character spans of that text, so relevance is the span rule of
`meridian.eval.spans`. No model writes a question or judges a passage.
"""

import json
import logging
import tarfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import httpx
from pydantic import BaseModel, ConfigDict

from meridian.common.config import file_sha256
from meridian.eval.spans import LabeledSpan
from meridian.ingest.parse import ParsedPaper, Section
from meridian.ingest.records import PaperMeta

logger = logging.getLogger(__name__)

# ============= Constants =============

PARSE_METHOD = "qasper"
# the dataset has one version of every paper and does not say which
PAPER_VERSION = 1
# evidence that is a figure or a table, given by its caption
FLOAT_MARKER = "FLOAT SELECTED"
NESTED_SECTION_SEPARATOR = " ::: "
DOWNLOAD_TIMEOUT_S = 120.0


# ============= Config =============


class DownloadConfig(BaseModel):
    """A published file with its checksum."""

    model_config = ConfigDict(extra="forbid")

    url: str
    sha256: str


class ArchiveConfig(DownloadConfig):
    """One published archive and the file in it that holds a split."""

    member: str


# ============= Records =============


@dataclass(frozen=True)
class PaperQuestion:
    """A question about one paper, with the passages that each annotator marked."""

    qid: str
    arxiv_id: str
    question: str
    evidence_list: tuple[tuple[LabeledSpan, ...], ...]


@dataclass
class QasperSplit:
    """Papers of a split, its questions with text evidence, and how many were left out."""

    paper_list: list[tuple[PaperMeta, ParsedPaper]]
    question_list: list[PaperQuestion]
    count_dict: dict[str, int]


# ============= Download =============


def fetch_archive(archive: DownloadConfig, data_dir: str | Path) -> Path:
    """
    Return the local path of a published file, downloading it when it is missing.

    Raises
    ------
    ValueError
        If the file does not have the recorded SHA-256.
    """
    path = Path(data_dir) / archive.url.rsplit("/", 1)[-1]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        logger.info("downloading dataset", extra={"url": archive.url})
        response = httpx.get(archive.url, timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)
        response.raise_for_status()
        partial_path = path.with_suffix(".partial")
        partial_path.write_bytes(response.content)
        partial_path.replace(path)
    digest = file_sha256(path)
    if digest != archive.sha256:
        raise ValueError(f"{path} has SHA-256 {digest}, expected {archive.sha256}")
    return path


# ============= Papers =============


def build_paper(
    arxiv_id: str, record: dict
) -> tuple[PaperMeta, ParsedPaper, dict[str, tuple[int, int]]]:
    """
    Turn one dataset record into a parsed paper.

    Parameters
    ----------
    arxiv_id : str
        Key of the record.
    record : dict
        `title`, `abstract`, and `full_text`, a list of sections with a name and paragraphs.

    Returns
    -------
    meta, paper, span_dict : tuple
        Metadata, the text with its sections, and the character range of every paragraph. A
        paragraph that occurs twice keeps its first range.
    """
    source_list = [("Abstract", [record["abstract"]])]
    source_list += [
        (section["section_name"] or "Untitled", section["paragraphs"])
        for section in record["full_text"]
    ]
    text = ""
    section_list: list[Section] = []
    span_dict: dict[str, tuple[int, int]] = {}
    for name, paragraph_list in source_list:
        title = name.replace(NESTED_SECTION_SEPARATOR, " / ")
        char_start = len(text)
        text += f"## {title}\n\n"
        for paragraph in (item.strip() for item in paragraph_list):
            if not paragraph:
                continue
            span_dict.setdefault(paragraph, (len(text), len(text) + len(paragraph)))
            text += f"{paragraph}\n\n"
        section_list.append(
            Section(
                index=len(section_list),
                title=title,
                level=2,
                char_start=char_start,
                char_end=len(text),
                page_start=1,
                page_end=1,
            )
        )
    paper = ParsedPaper(
        text=text,
        section_list=section_list,
        page_count=1,
        parse_method=PARSE_METHOD,
        o_fallback=False,
        parser_version=1,
        o_references_removed=True,
        page_offset_list=[0],
    )
    meta = PaperMeta(
        arxiv_id=arxiv_id,
        version=PAPER_VERSION,
        title=record["title"],
        authors=[],
        published="",
        updated="",
        primary_category="",
        abstract=record["abstract"],
    )
    return meta, paper, span_dict


# ============= Questions =============


def marked_spans(
    answer: dict, arxiv_id: str, span_dict: dict[str, tuple[int, int]]
) -> tuple[LabeledSpan, ...]:
    """
    Return the paragraphs that one annotator marked, in their order and without duplicates.

    Figures and tables are left out, because their content is not in the text. Marked section
    titles are left out as well: they are not passages.
    """
    if answer["unanswerable"]:
        return ()
    range_dict = {
        span_dict[item.strip()]: None
        for item in answer["evidence"]
        if FLOAT_MARKER not in item and item.strip() in span_dict
    }
    return tuple(LabeledSpan(arxiv_id, PAPER_VERSION, start, end) for start, end in range_dict)


def build_split(record_dict: dict[str, dict]) -> QasperSplit:
    """
    Turn the records of a split into papers and labeled questions.

    A question is kept when at least one annotator marked a paragraph of the text. The others are
    counted: `unanswerable` when every annotator found no answer in the paper, and
    `no_text_evidence` when the marked evidence is only a figure, a table, or a section title.
    """
    paper_list: list[tuple[PaperMeta, ParsedPaper]] = []
    question_list: list[PaperQuestion] = []
    counter: Counter[str] = Counter()
    for arxiv_id, record in record_dict.items():
        meta, paper, span_dict = build_paper(arxiv_id, record)
        paper_list.append((meta, paper))
        for item in record["qas"]:
            answer_list = [entry["answer"] for entry in item["answers"]]
            evidence_list = tuple(
                span_list
                for answer in answer_list
                if (span_list := marked_spans(answer, arxiv_id, span_dict))
            )
            counter["questions"] += 1
            if evidence_list:
                counter["used"] += 1
                question_list.append(
                    PaperQuestion(item["question_id"], arxiv_id, item["question"], evidence_list)
                )
            elif all(answer["unanswerable"] for answer in answer_list):
                counter["unanswerable"] += 1
            else:
                counter["no_text_evidence"] += 1
    count_dict = {
        name: counter[name] for name in ("questions", "used", "unanswerable", "no_text_evidence")
    }
    return QasperSplit(paper_list, question_list, {"papers": len(paper_list), **count_dict})


def load_split(archive: ArchiveConfig, data_dir: str | Path) -> QasperSplit:
    """Download a split when needed, check it, and return its papers and questions."""
    with tarfile.open(fetch_archive(archive, data_dir)) as tar:
        member = tar.extractfile(archive.member)
        if member is None:
            raise ValueError(f"{archive.member} is not a file in the archive")
        return build_split(json.load(member))
