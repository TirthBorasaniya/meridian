"""Read the uploaded contracts with the clause model, one after the other, in a background thread.

Every answer is stored before the next question is asked. After a stop, the reading asks only the
questions that have no answer yet.
"""

import logging
import threading
import time
from collections.abc import Callable, Sequence

from meridian.contracts.clause_model import (
    ClauseModel,
    ModelUnavailableError,
    ReadingStoppedError,
    clause_prompt,
    cut_windows,
    quote_chance,
)
from meridian.contracts.findings import Answer
from meridian.contracts.store import ContractRow, ContractStore

logger = logging.getLogger(__name__)

# ============= Constants =============

# readings in a row that end without a single new answer, for example because the process died
MAX_ATTEMPTS = 3
JOIN_TIMEOUT_S = 15.0
ERROR_FAILED = "This contract could not be checked. Upload the file again to retry."


# ============= One contract =============


def is_read(row: ContractRow, clause_count: int) -> bool:
    """Return whether every question about a contract is answered."""
    return bool(row.window_list) and row.answered >= len(row.window_list) * clause_count


def read_clauses(
    store: ContractStore,
    contract_id: str,
    model: ClauseModel,
    clause_list: Sequence[str],
    stop: Callable[[], bool],
) -> None:
    """
    Ask about every clause type in every window of a contract and store each answer.

    Raises
    ------
    ReadingStoppedError
        If `stop` returned true; what was answered until then is stored.
    """
    release = model.release
    text = store.document(contract_id).text
    window_list = cut_windows(text, model.offsets(text), release.windows)
    store.start_reading(contract_id, release.sha256, window_list)
    answered_set = {(a.clause, a.window) for a, _ in store.answers(contract_id, release.sha256)}
    for window in window_list:
        for clause in clause_list:
            if (clause, window) in answered_set:
                continue
            began = time.perf_counter()
            prompt = clause_prompt(text[slice(*window)], clause, release.questions[clause])
            reply = model.answer(prompt, stop)
            rule = release.abstain
            answer = Answer(
                clause=clause,
                window=window,
                text=reply.text,
                # without a fitted rule nothing is sure
                chance=quote_chance(reply, rule) if rule else 0.0,
                threshold=rule.threshold if rule else 1.0,
            )
            store.add_answer(contract_id, release.sha256, answer, time.perf_counter() - began)


# ============= Background thread =============


class ContractReader:
    """
    Reads contracts in the order of their upload.

    One contract at a time, because the questions about one window share its reading, and because
    the model already uses the processor fully.
    """

    def __init__(
        self,
        store: ContractStore,
        load_model: Callable[[], ClauseModel],
        clause_list: Sequence[str],
    ) -> None:
        self._store = store
        self._load_model = load_model
        self._clause_list = clause_list
        self._stopped = threading.Event()
        self._changed = threading.Event()
        self._thread = threading.Thread(target=self._run, name="contract-reader", daemon=True)
        # the contract that is being read now
        self.current_id: str | None = None
        # why no contract can be read
        self.problem = ""

    def start(self) -> None:
        """Start the thread."""
        self._thread.start()

    def wake(self) -> None:
        """Look for a new contract."""
        self._changed.set()

    def stop(self) -> None:
        """End the reading within an answer and wait for the thread."""
        self._stopped.set()
        self._changed.set()
        self._thread.join(JOIN_TIMEOUT_S)

    def _run(self) -> None:
        try:
            model = self._load_model()
        except ModelUnavailableError as error:
            logger.error("no clause model", extra={"reason": str(error)})
            self.problem = str(error)
            return
        missing_list = [c for c in self._clause_list if c not in model.release.questions]
        if missing_list:
            self.problem = f"The clause model does not know {', '.join(missing_list)}."
            return
        while not self._stopped.is_set():
            self._changed.clear()
            row = self._next(model.release.sha256)
            if row is None:
                self._changed.wait()
                continue
            self._read(row, model)

    def _next(self, model_sha256: str) -> ContractRow | None:
        """Return the oldest contract with an open question."""
        for row in self._store.contracts(self._clause_list):
            o_read = row.model_sha256 == model_sha256 and is_read(row, len(self._clause_list))
            if row.error or o_read:
                continue
            if row.attempts >= MAX_ATTEMPTS:
                logger.error("contract given up", extra={"contract_id": row.id})
                self._store.fail(row.id, ERROR_FAILED)
                continue
            return row
        return None

    def _read(self, row: ContractRow, model: ClauseModel) -> None:
        """Read one contract; a failure is recorded and does not end the thread."""
        self.current_id = row.id
        began = time.perf_counter()
        try:
            read_clauses(self._store, row.id, model, self._clause_list, self._stopped.is_set)
        except ReadingStoppedError:
            logger.info("reading stopped", extra={"contract_id": row.id})
        except Exception:
            logger.exception("reading failed", extra={"contract_id": row.id})
            self._store.fail(row.id, ERROR_FAILED)
        else:
            seconds = round(time.perf_counter() - began, 1)
            logger.info("contract read", extra={"contract_id": row.id, "seconds": seconds})
        finally:
            self.current_id = None
