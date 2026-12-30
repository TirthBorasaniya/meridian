"""What the review screen shows: a contract, its findings, their verdicts, the suggested changes,
and the decisions.

These models are the interface between the server and the screen. The text is cut into pieces here,
because a browser counts some characters twice and would shift every place after one of them.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from meridian.contracts.document import ContractDocument, Paragraph
from meridian.contracts.edits import Edit, segments_of, smallest
from meridian.contracts.findings import Answer, Finding, State, finding_of
from meridian.contracts.parties import Parties, acting_names, all_names, fill_names, needs_names
from meridian.contracts.playbook import Outcome, Playbook, Position, Verdict, check
from meridian.contracts.reading import is_read
from meridian.contracts.store import ContractRow, DecisionRow
from meridian.contracts.suggestions import Proposal, propose
from meridian.contracts.word import WordFile
from meridian.contracts.word_changes import is_trackable

HINT_COMMENT = (
    "Part of these words is a tracked change, a link, or a field already. The Word file gets a "
    "comment with the new words there and no tracked change."
)

# ============= Types =============


class Progress(StrEnum):
    """How far the reading of a contract is."""

    WAITING = "waiting"
    READING = "reading"
    DONE = "done"
    FAILED = "failed"
    # no clause model is there, so a contract is only shown
    NOT_CHECKED = "not_checked"


class Choice(StrEnum):
    """What a reviewer decided about the words of a clause."""

    # take the suggested words
    ACCEPT = "accept"
    # take the reviewer's own words
    CHANGE = "change"
    # keep the words of the contract
    REJECT = "reject"


class ContractSummary(BaseModel):
    """A contract in the list."""

    id: str
    name: str
    uploaded: str
    progress: Progress
    parts_read: int
    parts: int
    # clause types without a decision, once the contract is read
    open: int


class Piece(BaseModel):
    """A run of text that belongs to the same places."""

    text: str
    places: list[str]


class ReviewParagraph(BaseModel):
    """A paragraph with the number that Word shows in front of it."""

    label: str
    page: int | None
    pieces: list[Piece]


class ReviewPlace(BaseModel):
    """A passage, word for word from the contract."""

    id: str
    quote: str
    where: str
    sure: bool


class ReviewSegment(BaseModel):
    """A run of words that a change keeps, deletes, or inserts."""

    kind: Literal["kept", "deleted", "inserted"]
    text: str


class ReviewTarget(BaseModel):
    """The place of a change: words from a character of a paragraph on, or a new one behind it."""

    where: str
    paragraph: int
    start: int
    new_paragraph: bool


class ReviewEdit(ReviewTarget):
    """New words for a place of the contract, and how they look in the Word file."""

    text: str
    segments: list[ReviewSegment]
    # what the reviewer has to know about it
    hints: list[str]


class ReviewDecision(BaseModel):
    """The latest decision about a clause type, with the words that the contract gets."""

    choice: Choice
    note: str
    decided: str
    # made with another playbook or model than the ones shown
    outdated: bool
    edit: ReviewEdit | None


class ReviewParties(BaseModel):
    """What the contract calls us and the other party; both can be guessed or unknown."""

    we: str
    they: str
    # names in the contract to choose from
    known: list[str]


class ReviewFile(BaseModel):
    """The Word file with the changes, or why there is none."""

    name: str
    changes: int
    # the name on the changes, which the other party will see
    author: str
    problem: str


class ReviewClause(BaseModel):
    """One clause type: what was found, how it compares, what can change, and what was decided."""

    clause: str
    title: str
    state: State
    outcome: Outcome
    reason: str
    places: list[ReviewPlace]
    standard: str
    fallback: str
    unacceptable: str
    wording: str
    if_missing: str
    # where a change goes and the words that stand there now; a new paragraph replaces none
    target: ReviewTarget | None
    old: str
    # our wording for this place, or why there is none; both are empty when nothing has to change
    offer: str
    refusal: str
    suggestion: ReviewEdit | None
    # the suggestion waits for the names of the parties
    needs_names: bool
    decision: ReviewDecision | None


class Review(ContractSummary):
    """Everything about one contract."""

    seconds_left: int | None
    # why the reading ended or cannot start
    problem: str
    notices: list[str]
    paragraphs: list[ReviewParagraph]
    clauses: list[ReviewClause]
    parties: ReviewParties
    file: ReviewFile
    not_checked: list[str]
    playbook: str
    playbook_version: int


# ============= Building =============


def summary_of(
    row: ContractRow, clause_count: int, current_id: str | None, problem: str
) -> ContractSummary:
    """
    Return a contract as the list shows it.

    Parameters
    ----------
    row : ContractRow
        The contract.
    clause_count : int
        Clause types that are checked.
    current_id : str or None
        The contract that is being read now.
    problem : str
        Why no contract can be read, or an empty text.
    """
    if is_read(row, clause_count):
        progress = Progress.DONE
    elif row.error:
        progress = Progress.FAILED
    elif problem:
        progress = Progress.NOT_CHECKED
    else:
        progress = Progress.READING if row.id == current_id else Progress.WAITING
    return ContractSummary(
        id=row.id,
        name=row.name,
        uploaded=row.uploaded_utc,
        progress=progress,
        parts_read=min(row.answered // clause_count, len(row.window_list)),
        parts=len(row.window_list),
        open=clause_count - row.decided if progress == Progress.DONE else 0,
    )


def cut_pieces(
    text: str, paragraph: Paragraph, place_list: Sequence[tuple[str, int, int]]
) -> list[Piece]:
    """Cut a paragraph wherever a place starts or ends; `place_list` holds ids with ranges."""
    inside_list = [
        (place_id, max(start, paragraph.start), min(end, paragraph.end))
        for place_id, start, end in place_list
        if start < paragraph.end and end > paragraph.start
    ]
    edge_list = sorted(
        {paragraph.start, paragraph.end}
        | {start for _, start, _ in inside_list}
        | {end for _, _, end in inside_list}
    )
    return [
        Piece(
            text=text[first:last],
            places=[place_id for place_id, start, end in inside_list if start <= first < end],
        )
        for first, last in zip(edge_list, edge_list[1:], strict=False)
    ]


def seconds_left(row: ContractRow, answer_list: Sequence[tuple[Answer, float]]) -> int | None:
    """Estimate the time for the windows that are left from those that are read."""
    second_dict: dict[int, float] = defaultdict(float)
    for answer, seconds in answer_list:
        second_dict[answer.window[0]] += seconds
    # the last window with an answer may still be open
    read_list = [second_dict[start] for start in sorted(second_dict)[:-1]]
    if not read_list:
        return None
    left = len(row.window_list) - len(read_list)
    return round(sum(read_list) / len(read_list) * left)


# ============= One contract =============


@dataclass(frozen=True)
class Assessment:
    """One clause type of a contract: what was found, how it compares, and what can change."""

    position: Position
    finding: Finding
    verdict: Verdict
    # only for a contract that is read to the end
    proposal: Proposal | None


@dataclass(frozen=True)
class Case:
    """A contract with everything that is stored about it or derived from that."""

    row: ContractRow
    summary: ContractSummary
    document: ContractDocument
    answer_list: list[tuple[Answer, float]]
    assessment_list: list[Assessment]
    parties: Parties
    # the latest decision per clause type
    decision_dict: dict[str, DecisionRow]
    playbook: Playbook

    def is_outdated(self, decision: DecisionRow) -> bool:
        """Return whether a decision was made with another playbook or model, or without words."""
        shown = (self.playbook.sha256, self.row.model_sha256)
        o_wordless = decision.choice != Choice.REJECT and decision.edit is None
        return o_wordless or (decision.playbook_sha256, decision.model_sha256) != shown

    def named(self, edit: Edit) -> Edit:
        """Return an edit with the names of the parties in it."""
        return replace(edit, text=fill_names(edit.text, self.parties))

    def old_text(self, edit: Edit) -> str:
        """Return the words that an edit replaces."""
        return "" if edit.o_paragraph else self.document.text[edit.start : edit.end]

    def smallest(self, edit: Edit) -> Edit:
        """Return an edit with the names of the parties, cut to the words that it changes."""
        return smallest(self.named(edit), self.old_text(edit))

    def accepted(self) -> dict[str, Edit]:
        """Return the changes that a reviewer accepted or wrote, by clause type."""
        return {
            item.position.clause: self.smallest(decision.edit)
            for item in self.assessment_list
            if (decision := self.decision_dict.get(item.position.clause))
            and decision.edit
            and not self.is_outdated(decision)
        }


def assess(
    summary: ContractSummary,
    row: ContractRow,
    document: ContractDocument,
    answer_list: Sequence[tuple[Answer, float]],
    clause_list: Sequence[str],
    playbook: Playbook,
    parties: Parties,
) -> list[Assessment]:
    """Compare a contract with the playbook and look for changes, one clause type at a time."""
    o_stopped = summary.progress in {Progress.FAILED, Progress.NOT_CHECKED}
    names = all_names(document.text, parties)
    result = []
    for clause in clause_list:
        own_list = [answer for answer, _ in answer_list if answer.clause == clause]
        finding = finding_of(document.text, clause, own_list, len(row.window_list) or 1)
        if o_stopped and finding.state == State.WAITING:
            finding = replace(finding, state=State.NOT_CHECKED)
        position = playbook.position_for(clause)
        verdict = check(position, finding, document.text)
        # a later part of the contract can still change what was found
        o_done = summary.progress == Progress.DONE
        proposal = propose(position, finding, verdict, document, names) if o_done else None
        result.append(Assessment(position, finding, verdict, proposal))
    return result


def _change_where(document: ContractDocument, edit: Edit) -> str:
    """Return where a change goes, in words that a reader can look up."""
    if not edit.o_paragraph:
        return document.where(edit.start)
    like, behind = document.paragraph_at(edit.start), document.where(max(edit.end - 1, 0))
    if behind.startswith("Page"):
        return f"New paragraph on {behind.lower()}"
    named = like.section if like and like.section else behind.lower()
    return f"New paragraph after {named}"


def _target_of(document: ContractDocument, edit: Edit) -> ReviewTarget:
    """Return the place of an edit as the screen finds it."""
    index = max(document.index_at(max(edit.end - 1, 0) if edit.o_paragraph else edit.start), 0)
    return ReviewTarget(
        where=_change_where(document, edit),
        paragraph=index,
        start=0 if edit.o_paragraph else edit.start - document.paragraphs[index].start,
        new_paragraph=edit.o_paragraph,
    )


def _shown_edit(
    case: Case, word: WordFile | None, edit: Edit, hint_list: Sequence[str] = ()
) -> ReviewEdit:
    """Return an edit as the screen shows it."""
    named = case.named(edit)
    o_comment = word is not None and not is_trackable(word, case.smallest(edit))
    return ReviewEdit(
        **_target_of(case.document, edit).model_dump(),
        text=named.text,
        segments=[
            ReviewSegment(kind=item.kind, text=item.text)
            for item in segments_of(case.old_text(edit), named.text)
        ],
        hints=[*hint_list, *([HINT_COMMENT] if o_comment else [])],
    )


def _shown_clause(
    case: Case, word: WordFile | None, item: Assessment, place_list: list[ReviewPlace]
) -> ReviewClause:
    """Return one clause type as the screen shows it."""
    position, proposal = item.position, item.proposal
    decision = case.decision_dict.get(position.clause)
    edit = proposal.edit if proposal else None
    o_suggested = proposal is not None and proposal.o_suggested
    return ReviewClause(
        clause=position.clause,
        title=position.title,
        state=item.finding.state,
        outcome=item.verdict.outcome,
        reason=item.verdict.reason,
        places=place_list,
        standard=position.standard,
        fallback=position.fallback,
        unacceptable=position.unacceptable,
        wording=fill_names(position.wording, case.parties),
        if_missing=position.if_missing,
        target=_target_of(case.document, edit) if edit else None,
        old=case.old_text(edit) if edit else "",
        offer=case.named(edit).text
        if edit and proposal and (proposal.o_suggested or proposal.o_ready)
        else "",
        refusal=proposal.refusal if proposal else "",
        suggestion=_shown_edit(case, word, proposal.edit, proposal.hint_list)
        if proposal and o_suggested
        else None,
        needs_names=o_suggested and edit is not None and needs_names(edit.text, case.parties),
        decision=None
        if decision is None
        else ReviewDecision(
            choice=Choice(decision.choice),
            note=decision.note,
            decided=decision.decided_utc,
            outdated=case.is_outdated(decision),
            edit=_shown_edit(case, word, decision.edit) if decision.edit else None,
        ),
    )


def build_review(
    case: Case, known_list: Sequence[str], problem: str, word: WordFile | None, file: ReviewFile
) -> Review:
    """
    Return everything that the screen shows about one contract.

    Parameters
    ----------
    case : Case
        The contract.
    known_list : sequence of str
        Every clause type of the model.
    problem : str
        Why no contract can be read, or an empty text.
    word : WordFile or None
        The opened Word file, which tells whether a change can be tracked.
    file : ReviewFile
        The Word file with the changes.
    """
    summary, document = case.summary, case.document
    clause_result_list: list[ReviewClause] = []
    range_list: list[tuple[str, int, int]] = []
    for number, item in enumerate(case.assessment_list):
        place_list = []
        for place in item.finding.place_list:
            place_id = f"{number}-{place.start}"
            range_list.append((place_id, place.start, place.end))
            place_list.append(
                ReviewPlace(
                    id=place_id,
                    quote=document.text[place.start : place.end],
                    where=document.where(place.start),
                    sure=place.o_sure,
                )
            )
        clause_result_list.append(_shown_clause(case, word, item, place_list))
    o_stopped = summary.progress in {Progress.FAILED, Progress.NOT_CHECKED}
    checked_set = {item.position.clause for item in case.assessment_list}
    return Review(
        **summary.model_dump(),
        seconds_left=seconds_left(case.row, case.answer_list)
        if summary.progress == Progress.READING
        else None,
        problem=case.row.error or (problem if o_stopped else ""),
        notices=document.notices,
        paragraphs=[
            ReviewParagraph(
                label=paragraph.label,
                page=paragraph.page,
                pieces=cut_pieces(document.text, paragraph, range_list),
            )
            for paragraph in document.paragraphs
        ],
        clauses=clause_result_list,
        parties=ReviewParties(
            we=case.parties.we, they=case.parties.they, known=acting_names(document.text)
        ),
        file=file,
        not_checked=[clause for clause in known_list if clause not in checked_set],
        playbook=case.playbook.name,
        playbook_version=case.playbook.version,
    )
