"""Contracts, model answers, and decisions in one SQLite file.

Only what cannot be computed again is stored: the uploaded file, its text, every answer of the
model, the names of the parties, and every decision with the words that were accepted. Findings,
verdicts, suggestions, and progress are derived from these, so a stop at any moment leaves nothing
half done and the reading goes on where it was.
"""

import json
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

from meridian.contracts.clause_model import Span
from meridian.contracts.document import READER_VERSION, ContractDocument
from meridian.contracts.edits import Edit
from meridian.contracts.findings import Answer
from meridian.contracts.parties import Parties

# ============= Schema =============

# one script per version of the file; a new version adds a script and never changes an old one
MIGRATION_LIST = [
    """
    CREATE TABLE contracts (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        sha256 TEXT NOT NULL,
        uploaded_utc TEXT NOT NULL,
        reader_version INTEGER NOT NULL,
        document_json TEXT NOT NULL,
        model_sha256 TEXT NOT NULL DEFAULT '',
        windows_json TEXT NOT NULL DEFAULT '[]',
        attempts INTEGER NOT NULL DEFAULT 0,
        error TEXT NOT NULL DEFAULT '',
        UNIQUE (sha256, reader_version)
    );
    CREATE TABLE answers (
        contract_id TEXT NOT NULL REFERENCES contracts (id),
        model_sha256 TEXT NOT NULL,
        clause TEXT NOT NULL,
        window_start INTEGER NOT NULL,
        window_end INTEGER NOT NULL,
        text TEXT NOT NULL,
        chance REAL NOT NULL,
        threshold REAL NOT NULL,
        seconds REAL NOT NULL,
        PRIMARY KEY (contract_id, model_sha256, clause, window_start)
    );
    CREATE TABLE decisions (
        id INTEGER PRIMARY KEY,
        contract_id TEXT NOT NULL REFERENCES contracts (id),
        clause TEXT NOT NULL,
        choice TEXT NOT NULL,
        note TEXT NOT NULL,
        outcome TEXT NOT NULL,
        model_sha256 TEXT NOT NULL,
        playbook_version INTEGER NOT NULL,
        playbook_sha256 TEXT NOT NULL,
        decided_utc TEXT NOT NULL
    );
    CREATE INDEX decisions_by_contract ON decisions (contract_id, clause, id);
    """,
    # suggested edits: the names of the parties, and the words that a reviewer accepted
    """
    ALTER TABLE contracts ADD COLUMN we TEXT NOT NULL DEFAULT '';
    ALTER TABLE contracts ADD COLUMN they TEXT NOT NULL DEFAULT '';
    ALTER TABLE decisions ADD COLUMN edit_json TEXT NOT NULL DEFAULT '';
    UPDATE decisions SET choice = 'reject' WHERE choice = 'no_change';
    """,
]
# a decision counts when it is the latest about its clause and was made with this playbook and
# model; before there were edits, a wish for a change had no words, so it has to be made again
CONTRACT_QUERY = """
    SELECT id, name, uploaded_utc, model_sha256, windows_json, attempts, error, we, they,
        (SELECT COUNT(*) FROM answers a
         WHERE a.contract_id = c.id AND a.model_sha256 = c.model_sha256
           AND a.clause IN (SELECT value FROM json_each(:clauses))) AS answered,
        (SELECT COUNT(*) FROM decisions d
         WHERE d.id IN (SELECT MAX(id) FROM decisions WHERE contract_id = c.id GROUP BY clause)
           AND d.model_sha256 = c.model_sha256 AND d.playbook_sha256 = :playbook
           AND (d.choice = 'reject' OR d.edit_json <> '')
           AND d.clause IN (SELECT value FROM json_each(:clauses))) AS decided
    FROM contracts c
    WHERE :id IS NULL OR id = :id
    ORDER BY rowid
"""
FILE_SUFFIX_DICT = {"word": ".docx", "pdf": ".pdf"}
LOCK_TIMEOUT_S = 10.0


# ============= Rows =============


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class ContractRow:
    """A contract without its text, with how many questions are answered and decided."""

    id: str
    name: str
    uploaded_utc: str
    model_sha256: str
    window_list: list[Span]
    attempts: int
    error: str
    # the names that the reviewer gave the parties
    parties: Parties
    answered: int
    decided: int


@dataclass(frozen=True)
class DecisionRow:
    """What a reviewer decided about one clause type, and what they saw when they did."""

    clause: str
    choice: str
    note: str
    outcome: str
    model_sha256: str
    playbook_version: int
    playbook_sha256: str
    # the new words and their place, unless the contract stays as it is
    edit: Edit | None = None
    decided_utc: str = field(default_factory=_now)


# ============= Store =============


class ContractStore:
    """The folder with the uploaded files and the database; safe to use from several threads."""

    def __init__(self, folder: str | Path) -> None:
        self.folder = Path(folder)
        # contracts are confidential, so other users of the computer cannot open the folder
        self.folder.mkdir(parents=True, exist_ok=True, mode=0o700)
        (self.folder / "files").mkdir(exist_ok=True)
        self._path = self.folder / "contracts.sqlite"
        self._migrate()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a connection whose changes are saved together or not at all."""
        connection = sqlite3.connect(self._path, timeout=LOCK_TIMEOUT_S)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys = ON")
            with connection:
                yield connection
        finally:
            connection.close()

    def _migrate(self) -> None:
        """Bring the file to the current version."""
        with self._connect() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version > len(MIGRATION_LIST):
                raise RuntimeError(f"{self._path} was written by a newer version of Meridian")
            for number, script in enumerate(MIGRATION_LIST[version:], start=version + 1):
                connection.executescript(f"BEGIN;{script}PRAGMA user_version = {number};COMMIT;")

    # ---------- contracts ----------

    def add_contract(self, name: str, data: bytes, sha256: str, document: ContractDocument) -> str:
        """
        Store an uploaded contract and return its id.

        A file that is already there keeps its id, and a failed reading of it starts again. After a
        change of the reader it becomes a new contract, because places belong to the old text. The
        file is always written, so an upload repairs one that was lost or damaged.
        """
        path = self.folder / "files" / f"{sha256}{FILE_SUFFIX_DICT[document.kind]}"
        partial_path = path.with_name(f"{uuid.uuid4().hex}.partial")
        partial_path.write_bytes(data)
        partial_path.replace(path)
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO contracts (id, name, sha256, uploaded_utc, reader_version,"
                " document_json) VALUES (?, ?, ?, ?, ?, ?)"
                " ON CONFLICT (sha256, reader_version) DO UPDATE SET error = '', attempts = 0",
                (
                    uuid.uuid4().hex,
                    name,
                    sha256,
                    _now(),
                    READER_VERSION,
                    document.model_dump_json(),
                ),
            )
            row = connection.execute(
                "SELECT id FROM contracts WHERE sha256 = ? AND reader_version = ?",
                (sha256, READER_VERSION),
            ).fetchone()
        return row["id"]

    def contracts(
        self, clause_list: Sequence[str], playbook_sha256: str = "", contract_id: str | None = None
    ) -> list[ContractRow]:
        """
        Return the contracts, oldest first.

        Parameters
        ----------
        clause_list : sequence of str
            Clause types whose answers and decisions are counted.
        playbook_sha256 : str
            Decisions under another playbook do not count.
        contract_id : str or None
            Return only this contract.
        """
        with self._connect() as connection:
            row_list = connection.execute(
                CONTRACT_QUERY,
                {
                    "clauses": json.dumps(list(clause_list)),
                    "playbook": playbook_sha256,
                    "id": contract_id,
                },
            ).fetchall()
        result = []
        for row in row_list:
            value_dict = dict(row)
            window_list = [
                (start, end) for start, end in json.loads(value_dict.pop("windows_json"))
            ]
            parties = Parties(value_dict.pop("we"), value_dict.pop("they"))
            result.append(ContractRow(window_list=window_list, parties=parties, **value_dict))
        return result

    def document(self, contract_id: str) -> ContractDocument:
        """Return the text of a contract with its places."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT document_json FROM contracts WHERE id = ?", (contract_id,)
            ).fetchone()
        return ContractDocument.model_validate_json(row["document_json"])

    def file(self, contract_id: str) -> bytes:
        """Return the uploaded file of a contract."""
        with self._connect() as connection:
            row = connection.execute(
                "SELECT sha256, json_extract(document_json, '$.kind') AS kind"
                " FROM contracts WHERE id = ?",
                (contract_id,),
            ).fetchone()
        name = f"{row['sha256']}{FILE_SUFFIX_DICT[row['kind']]}"
        return (self.folder / "files" / name).read_bytes()

    def set_parties(self, contract_id: str, parties: Parties) -> None:
        """Store the names that the reviewer gave the parties."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE contracts SET we = ?, they = ? WHERE id = ?",
                (parties.we, parties.they, contract_id),
            )

    # ---------- reading ----------

    def start_reading(self, contract_id: str, model_sha256: str, window_list: list[Span]) -> None:
        """Record the model and the windows of a reading, and count the attempt."""
        with self._connect() as connection:
            connection.execute(
                "UPDATE contracts SET model_sha256 = ?, windows_json = ?, attempts = attempts + 1"
                " WHERE id = ?",
                (model_sha256, json.dumps(window_list), contract_id),
            )

    def add_answer(
        self,
        contract_id: str,
        model_sha256: str,
        answer: Answer,
        seconds: float,
    ) -> None:
        """Store one answer; a reading that makes progress may be interrupted without limit."""
        with self._connect() as connection:
            connection.execute(
                "INSERT OR REPLACE INTO answers VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    contract_id,
                    model_sha256,
                    answer.clause,
                    *answer.window,
                    answer.text,
                    answer.chance,
                    answer.threshold,
                    seconds,
                ),
            )
            connection.execute("UPDATE contracts SET attempts = 0 WHERE id = ?", (contract_id,))

    def answers(self, contract_id: str, model_sha256: str) -> list[tuple[Answer, float]]:
        """Return the answers of a model about a contract, with the seconds each took."""
        with self._connect() as connection:
            row_list = connection.execute(
                "SELECT clause, window_start, window_end, text, chance, threshold, seconds"
                " FROM answers WHERE contract_id = ? AND model_sha256 = ? ORDER BY window_start",
                (contract_id, model_sha256),
            ).fetchall()
        return [
            (
                Answer(
                    clause=row["clause"],
                    window=(row["window_start"], row["window_end"]),
                    text=row["text"],
                    chance=row["chance"],
                    threshold=row["threshold"],
                ),
                row["seconds"],
            )
            for row in row_list
        ]

    def fail(self, contract_id: str, error: str) -> None:
        """Record why a contract cannot be read; an upload of the same file tries again."""
        with self._connect() as connection:
            connection.execute("UPDATE contracts SET error = ? WHERE id = ?", (error, contract_id))

    # ---------- decisions ----------

    def add_decision(self, contract_id: str, decision: DecisionRow) -> None:
        """Store a decision; earlier ones about the same clause stay as history."""
        with self._connect() as connection:
            connection.execute(
                "INSERT INTO decisions (contract_id, clause, choice, note, outcome, model_sha256,"
                " playbook_version, playbook_sha256, edit_json, decided_utc)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    contract_id,
                    decision.clause,
                    decision.choice,
                    decision.note,
                    decision.outcome,
                    decision.model_sha256,
                    decision.playbook_version,
                    decision.playbook_sha256,
                    json.dumps(asdict(decision.edit)) if decision.edit else "",
                    decision.decided_utc,
                ),
            )

    def decisions(self, contract_id: str) -> dict[str, DecisionRow]:
        """Return the latest decision per clause type."""
        with self._connect() as connection:
            row_list = connection.execute(
                "SELECT clause, choice, note, outcome, model_sha256, playbook_version,"
                " playbook_sha256, edit_json, decided_utc FROM decisions"
                " WHERE contract_id = ? ORDER BY id",
                (contract_id,),
            ).fetchall()
        result = {}
        for row in row_list:
            value_dict = dict(row)
            edit_json = value_dict.pop("edit_json")
            edit = Edit(**json.loads(edit_json)) if edit_json else None
            result[row["clause"]] = DecisionRow(edit=edit, **value_dict)
        return result
