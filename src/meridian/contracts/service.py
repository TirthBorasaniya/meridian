"""The contract review behind the API: uploads, reviews, and decisions."""

import hashlib
import logging
from collections.abc import Callable, Sequence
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
from meridian.contracts.document import read_contract
from meridian.contracts.playbook import Playbook
from meridian.contracts.reading import ContractReader
from meridian.contracts.review import (
    Choice,
    ContractSummary,
    Progress,
    Review,
    build_review,
    summary_of,
)
from meridian.contracts.store import ContractRow, ContractStore, DecisionRow

logger = logging.getLogger(__name__)


class NotDecidableError(ValueError):
    """A decision about something that nobody can judge yet; the message is for the reviewer."""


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

    def review(self, contract_id: str) -> Review:
        """Return everything about one contract; raise `KeyError` when it does not exist."""
        row = self._row(contract_id)
        return build_review(
            summary=self._summary(row),
            row=row,
            document=self._store.document(contract_id),
            answer_list=self._store.answers(contract_id, row.model_sha256),
            decision_dict=self._store.decisions(contract_id),
            clause_list=self.config.clauses,
            known_list=self.known_list,
            playbook=self.playbook,
            problem=self.reader.problem,
        )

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

    def decide(self, contract_id: str, clause: str, choice: Choice, note: str) -> Review:
        """
        Store what a reviewer decided about a clause type.

        Raises
        ------
        KeyError
            If the contract does not exist.
        NotDecidableError
            If the clause type is not checked, or the contract is not read to the end.
        """
        review = self.review(contract_id)
        item = next((item for item in review.clauses if item.clause == clause), None)
        if item is None:
            raise NotDecidableError("This clause type is not checked.")
        if review.progress != Progress.DONE:
            raise NotDecidableError("This contract is not read to the end yet.")
        self._store.add_decision(
            contract_id,
            DecisionRow(
                clause=clause,
                choice=choice,
                note=note,
                outcome=item.outcome,
                model_sha256=self._row(contract_id).model_sha256,
                playbook_version=self.playbook.version,
                playbook_sha256=self.playbook.sha256,
            ),
        )
        return self.review(contract_id)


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
