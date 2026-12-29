"""What the review screen shows: a contract, its findings, their verdicts, and the decisions.

These models are the interface between the server and the screen. The text is cut into pieces here,
because a browser counts some characters twice and would shift every place after one of them.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import replace
from enum import StrEnum

from pydantic import BaseModel

from meridian.contracts.document import ContractDocument, Paragraph
from meridian.contracts.findings import Answer, Finding, State, finding_of
from meridian.contracts.playbook import Outcome, Playbook, check
from meridian.contracts.reading import is_read
from meridian.contracts.store import ContractRow, DecisionRow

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
    """What a reviewer decided about a clause."""

    NO_CHANGE = "no_change"
    CHANGE = "change"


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


class ReviewDecision(BaseModel):
    """The latest decision about a clause type."""

    choice: Choice
    note: str
    decided: str
    # made with another playbook or model than the ones shown
    outdated: bool


class ReviewClause(BaseModel):
    """One clause type: what was found, how it compares, and what was decided."""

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
    decision: ReviewDecision | None


class Review(ContractSummary):
    """Everything about one contract."""

    seconds_left: int | None
    # why the reading ended or cannot start
    problem: str
    notices: list[str]
    paragraphs: list[ReviewParagraph]
    clauses: list[ReviewClause]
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


def build_review(
    summary: ContractSummary,
    row: ContractRow,
    document: ContractDocument,
    answer_list: Sequence[tuple[Answer, float]],
    decision_dict: dict[str, DecisionRow],
    clause_list: Sequence[str],
    known_list: Sequence[str],
    playbook: Playbook,
    problem: str,
) -> Review:
    """
    Return everything that the screen shows about one contract.

    Parameters
    ----------
    summary : ContractSummary
        The contract as the list shows it.
    row : ContractRow
        The contract.
    document : ContractDocument
        Its text.
    answer_list : sequence of (Answer, float)
        The answers of the model so far, with their seconds.
    decision_dict : dict of str to DecisionRow
        The latest decision per clause type.
    clause_list : sequence of str
        Clause types that are checked.
    known_list : sequence of str
        Every clause type of the model.
    playbook : Playbook
        The positions.
    problem : str
        Why no contract can be read, or an empty text.
    """
    o_stopped = summary.progress in {Progress.FAILED, Progress.NOT_CHECKED}
    clause_result_list: list[ReviewClause] = []
    range_list: list[tuple[str, int, int]] = []
    for number, clause in enumerate(clause_list):
        own_list = [answer for answer, _ in answer_list if answer.clause == clause]
        finding: Finding = finding_of(document.text, clause, own_list, len(row.window_list) or 1)
        if o_stopped and finding.state == State.WAITING:
            finding = replace(finding, state=State.NOT_CHECKED)
        position = playbook.position_for(clause)
        verdict = check(position, finding, document.text)
        place_list = []
        for place in finding.place_list:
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
        decision = decision_dict.get(clause)
        clause_result_list.append(
            ReviewClause(
                **position.model_dump(exclude={"rule"}),
                state=finding.state,
                outcome=verdict.outcome,
                reason=verdict.reason,
                places=place_list,
                decision=None
                if decision is None
                else ReviewDecision(
                    choice=Choice(decision.choice),
                    note=decision.note,
                    decided=decision.decided_utc,
                    outdated=(decision.playbook_sha256, decision.model_sha256)
                    != (playbook.sha256, row.model_sha256),
                ),
            )
        )
    return Review(
        **summary.model_dump(),
        seconds_left=seconds_left(row, answer_list)
        if summary.progress == Progress.READING
        else None,
        problem=row.error or (problem if o_stopped else ""),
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
        not_checked=[clause for clause in known_list if clause not in clause_list],
        playbook=playbook.name,
        playbook_version=playbook.version,
    )
