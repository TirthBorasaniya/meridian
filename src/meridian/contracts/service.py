"""The contract review behind the API: uploads, reviews, decisions, and the Word file with the
accepted changes."""

import getpass
import hashlib
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from meridian.common.config import (
    ContractsConfig,
    config_dir,
    get_contracts_config,
    load_config,
)
from meridian.common.settings import get_settings
from meridian.contracts.clause_model import (
    DESCRIPTION_FILE,
    ClauseModel,
    load_clause_model,
    read_release,
)
from meridian.contracts.document import UnreadableError, read_contract
from meridian.contracts.edits import Edit
from meridian.contracts.parties import Parties, guess_parties, needs_names
from meridian.contracts.playbook import Playbook
from meridian.contracts.reading import ContractReader
from meridian.contracts.review import (
    Case,
    Choice,
    ContractSummary,
    Progress,
    Review,
    ReviewFile,
    assess,
    build_review,
    summary_of,
)
from meridian.contracts.store import ContractRow, ContractStore, DecisionRow
from meridian.contracts.suggestions import Proposal
from meridian.contracts.word import WordFile, open_word
from meridian.contracts.word_changes import (
    NamedEdit,
    UnwritableError,
    check_writable,
    write_changes,
)

logger = logging.getLogger(__name__)

# ============= Messages =============

PROBLEM_PDF = (
    "A PDF cannot hold tracked changes. Upload the Word file of this contract to get them."
)
PROBLEM_FILE = "The uploaded file cannot be read any more. Upload it again."
PROBLEM_NOT_CLEAN = (
    "The changes could not be written without touching other text, so there is no file."
)
PROBLEM_NAMES = "Enter the names of the parties first."
PROBLEM_OVERLAP = (
    "This change overlaps the one for \u201c{title}\u201d. Reject one of them, or write both into "
    "one change."
)


# ============= Service =============


class NotDecidableError(ValueError):
    """A decision that cannot be taken; the message is written for the reviewer."""


class ContractService:
    """Ties the store, the reader, and the playbook together."""

    def __init__(
        self,
        config: ContractsConfig,
        playbook: Playbook,
        store: ContractStore,
        load_model: Callable[[], ClauseModel],
        known_list: Sequence[str] = (),
    ) -> None:
        self.config = config
        self.playbook = playbook
        self.known_list = known_list
        self.author = config.change_author or computer_user()
        self._store = store
        self.reader = ContractReader(store, load_model, config.clauses)
        # a mistake in the files shows at the start and not in front of a reviewer
        for clause in config.clauses:
            playbook.position_for(clause)

    # ---------- reading ----------

    def _summary(self, row: ContractRow) -> ContractSummary:
        return summary_of(
            row, len(self.config.clauses), self.reader.current_id, self.reader.problem
        )

    def _row(self, contract_id: str) -> ContractRow:
        """Return one contract; raise `KeyError` when it does not exist."""
        row_list = self._store.contracts(self.config.clauses, self.playbook.sha256, contract_id)
        if not row_list:
            raise KeyError(contract_id)
        return row_list[0]

    def summaries(self) -> list[ContractSummary]:
        """Return every contract, newest first."""
        row_list = self._store.contracts(self.config.clauses, self.playbook.sha256)
        return [self._summary(row) for row in reversed(row_list)]

    def _case(self, contract_id: str) -> Case:
        """Return a contract with all that follows from it; raise `KeyError` when there is none."""
        row = self._row(contract_id)
        summary, document = self._summary(row), self._store.document(contract_id)
        answer_list = self._store.answers(contract_id, row.model_sha256)
        guess = guess_parties(document.text, self.playbook.names)
        parties = Parties(row.parties.we or guess.we, row.parties.they or guess.they)
        return Case(
            row=row,
            summary=summary,
            document=document,
            answer_list=answer_list,
            assessment_list=assess(
                summary, row, document, answer_list, self.config.clauses, self.playbook, parties
            ),
            parties=parties,
            decision_dict=self._store.decisions(contract_id),
            playbook=self.playbook,
        )

    def _open_word(self, case: Case) -> WordFile:
        """Return the Word file of a contract; raise `UnwritableError` if it can take no changes."""
        if case.document.kind != "word":
            raise UnwritableError(PROBLEM_PDF)
        try:
            word = open_word(self._store.file(case.row.id))
        except (OSError, UnreadableError) as error:
            raise UnwritableError(PROBLEM_FILE) from error
        # places belong to the text that was read at the upload
        if word.document.text != case.document.text:
            raise UnwritableError(PROBLEM_FILE)
        check_writable(word)
        return word

    def _shown(self, case: Case) -> Review:
        """Return a contract as the screen shows it."""
        word, problem = None, ""
        if case.summary.progress == Progress.DONE:
            try:
                word = self._open_word(case)
            except UnwritableError as error:
                problem = str(error)
        file = ReviewFile(
            name=changed_name(case.row.name),
            changes=len(case.accepted()),
            author=self.author,
            problem=problem,
        )
        return build_review(case, self.known_list, self.reader.problem, word, file)

    def review(self, contract_id: str) -> Review:
        """Return everything about one contract; raise `KeyError` when it does not exist."""
        return self._shown(self._case(contract_id))

    def word_file(self, contract_id: str) -> tuple[str, bytes]:
        """
        Return the name and the bytes of the Word file with the accepted changes.

        Raises
        ------
        KeyError
            If the contract does not exist.
        UnwritableError
            If there is nothing to write, or the file cannot take changes.
        """
        case = self._case(contract_id)
        self._open_word(case)
        edit_dict = case.accepted()
        if not edit_dict:
            raise UnwritableError("No change is accepted yet.")
        title_dict = {item.position.clause: item.position.title for item in case.assessment_list}
        # the file can go to the other party, so a comment names the rule and says nothing about it
        item_list = [
            NamedEdit(edit, f"{title_dict[clause]} (playbook version {self.playbook.version})")
            for clause, edit in edit_dict.items()
        ]
        moment = max(datetime.fromisoformat(case.decision_dict[c].decided_utc) for c in edit_dict)
        try:
            written = write_changes(self._store.file(contract_id), item_list, self.author, moment)
        except RuntimeError as error:
            logger.exception("changes not written", extra={"contract_id": contract_id})
            raise UnwritableError(PROBLEM_NOT_CLEAN) from error
        logger.info(
            "changes written",
            extra={
                "contract_id": contract_id,
                "tracked": written.tracked,
                "commented": written.commented,
            },
        )
        return changed_name(case.row.name), written.data

    # ---------- writing ----------

    def upload(self, name: str, data: bytes) -> ContractSummary:
        """
        Store a contract and queue it for the model.

        Raises
        ------
        UnreadableError
            If the file is no readable contract.
        """
        limits = self.config.limits
        document = read_contract(data, limits.characters, limits.pdf_pages)
        sha256 = hashlib.sha256(data).hexdigest()
        contract_id = self._store.add_contract(name, data, sha256, document)
        logger.info(
            "contract uploaded",
            extra={"contract_id": contract_id, "characters": len(document.text)},
        )
        self.reader.wake()
        return self._summary(self._row(contract_id))

    def set_parties(self, contract_id: str, parties: Parties) -> Review:
        """
        Store what the contract calls the parties; an empty name is guessed again.

        The names tell whose right a passage is about. So an accepted suggestion that is not made
        under the new names has to be decided again.
        """
        self._row(contract_id)
        self._store.set_parties(contract_id, parties)
        case = self._case(contract_id)
        for item in case.assessment_list:
            decision = case.decision_dict.get(item.position.clause)
            if decision is None or decision.choice != Choice.ACCEPT or case.is_outdated(decision):
                continue
            proposal = item.proposal
            if proposal is None or not proposal.o_suggested or proposal.edit != decision.edit:
                # a decision without a playbook counts as made under another one
                self._store.add_decision(contract_id, replace(decision, playbook_sha256=""))
        return self.review(contract_id)

    def decide(
        self, contract_id: str, clause: str, choice: Choice, note: str = "", text: str = ""
    ) -> Review:
        """
        Store what a reviewer decided about a clause type.

        Parameters
        ----------
        contract_id, clause : str
            The contract and the clause type.
        choice : Choice
            Take the suggested words, take other words, or keep those of the contract.
        note : str
            A note for ourselves. It never leaves this computer.
        text : str
            The new words. An accepted suggestion comes back as it was shown, so nobody accepts
            words that they have not seen.

        Raises
        ------
        KeyError
            If the contract does not exist.
        NotDecidableError
            If the clause type is not checked, the contract is not read to the end, or the words
            cannot be taken.
        """
        case = self._case(contract_id)
        item = next((i for i in case.assessment_list if i.position.clause == clause), None)
        if item is None:
            raise NotDecidableError("This clause type is not checked.")
        if item.proposal is None:
            raise NotDecidableError("This contract is not read to the end yet.")
        edit = None if choice == Choice.REJECT else _edit_of(case, item.proposal, choice, text)
        own = case.smallest(edit) if edit else None
        for other, taken in case.accepted().items():
            if own is not None and other != clause and own.overlaps(taken):
                title = self.playbook.position_for(other).title
                raise NotDecidableError(PROBLEM_OVERLAP.format(title=title))
        self._store.add_decision(
            contract_id,
            DecisionRow(
                clause=clause,
                choice=choice,
                note=note,
                outcome=item.verdict.outcome,
                model_sha256=case.row.model_sha256,
                playbook_version=self.playbook.version,
                playbook_sha256=self.playbook.sha256,
                edit=edit,
            ),
        )
        return self.review(contract_id)


def _edit_of(case: Case, proposal: Proposal, choice: Choice, text: str) -> Edit:
    """Return the change that a decision asks for; raise `NotDecidableError` when it cannot be."""
    edit = proposal.edit
    if choice == Choice.ACCEPT:
        if not proposal.o_suggested:
            raise NotDecidableError("There is no suggested change to accept.")
        if needs_names(edit.text, case.parties):
            raise NotDecidableError(PROBLEM_NAMES)
        if text != case.named(edit).text:
            raise NotDecidableError("The suggestion has changed since you saw it. Check it again.")
        # the names stay open in it, so a corrected name reaches the changes that were accepted
        return edit
    text = text.replace("\r\n", "\n").strip()
    if needs_names(text, case.parties):
        raise NotDecidableError(PROBLEM_NAMES)
    if edit.o_paragraph and not text:
        raise NotDecidableError("A new paragraph needs words.")
    if not edit.o_paragraph and text == case.document.text[edit.start : edit.end]:
        raise NotDecidableError("These are the words of the contract, so nothing would change.")
    return replace(edit, text=text)


def changed_name(name: str) -> str:
    """Return the name of a file with changes, such as "msa (changes).docx"."""
    return f"{name.removesuffix('.docx').removesuffix('.DOCX')} (changes).docx"


def computer_user() -> str:
    """Return the name of the person who uses this computer, as Word would write it."""
    try:
        import pwd

        name = pwd.getpwuid(os.getuid()).pw_gecos.split(",")[0].strip()
    except (ImportError, KeyError):
        name = ""
    return name or getpass.getuser()


def build_service() -> ContractService:
    """Build the service from the settings and the config files."""
    settings, config = get_settings(), get_contracts_config()
    playbook = load_config(Playbook, config_dir() / config.playbook)
    folder = Path(settings.clause_model_dir).expanduser()
    known_list = (
        list(read_release(folder).questions) if (folder / DESCRIPTION_FILE).is_file() else []
    )
    return ContractService(
        config,
        playbook,
        ContractStore(Path(settings.contracts_dir).expanduser()),
        lambda: load_clause_model(folder, config.model_threads),
        known_list,
    )
