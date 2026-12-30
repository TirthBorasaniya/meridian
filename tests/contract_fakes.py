"""A clause model without a language model, and the steps of a review, for the contract tests."""

import json
import re
import time
from collections.abc import Callable

from fastapi.testclient import TestClient

from meridian.contracts.clause_model import ClauseRelease, ReadingStoppedError, Reply, Span

QUESTION = (
    'Highlight the parts (if any) of this contract related to "Governing Law" that should be '
    "reviewed by a lawyer. Details: Which state/country's law governs the interpretation of the "
    "contract?"
)
# falls below the threshold when the answer "none" was likely
RULE = {
    "threshold": 0.5,
    "confidence": {
        "features": [
            "quotes",
            "none_logit_of_none",
            "none_logit_of_quotes",
            "mean_logprob_of_quotes",
            "min_logprob_of_quotes",
        ],
        "center": [0.0, 0.0, 0.0, 0.0, 0.0],
        "scale": [1.0, 1.0, 1.0, 1.0, 1.0],
        "weights": [0.0, 0.0, 0.0, -1.0, 0.5, 0.1],
    },
}
RELEASE = {
    "name": "fake_model",
    "file": "fake.gguf",
    "sha256": "0" * 64,
    "windows": {"tokens": 40, "overlap": 8},
    "context_tokens": 400,
    "max_answer_tokens": 64,
    "questions": {
        "Governing Law": QUESTION,
        "Renewal Term": "Details: What is the renewal term?",
        "Notice Period To Terminate Renewal": "Details: What is the notice period?",
        "Insurance": "Details: Is there a requirement for insurance?",
        "Exclusivity": "Details: Is there an exclusive dealing commitment?",
    },
    "abstain": RULE,
}


class FakeClauseModel:
    """
    Answers by rule: `reply_dict` maps a clause type to a function of the window text.

    A function returns the quotes, or a pair of the answer text and the probability of "none".
    """

    def __init__(self, reply_dict: dict[str, Callable], release: dict | None = None) -> None:
        self.release = ClauseRelease.model_validate(release or RELEASE)
        self.reply_dict = reply_dict
        self.asked_list: list[tuple[str, str]] = []

    def offsets(self, text: str) -> list[Span]:
        """Count every word as a token."""
        return [match.span() for match in re.finditer(r"\S+", text)]

    def answer(self, prompt: str, stop: Callable[[], bool]) -> Reply:
        """Answer from the rule of the clause type."""
        if stop():
            raise ReadingStoppedError
        window = prompt.split("<contract>\n", 1)[1].rsplit("\n</contract>", 1)[0]
        clause = prompt.rsplit("\nClause: ", 1)[1].split("\nDefinition: ", 1)[0]
        self.asked_list.append((clause, window))
        rule = self.reply_dict.get(clause)
        result = rule(window) if rule else []
        text, none_probability = (
            result if isinstance(result, tuple) else (json.dumps(result), 0.001)
        )
        return Reply(text, mean_logprob=-0.01, min_logprob=-0.1, none_probability=none_probability)


def sentences_with(word: str) -> Callable[[str], list[str]]:
    """Return a rule that quotes every sentence with a word."""
    return lambda window: [s for s in re.findall(r"[^.\n]*\.", window) if word in s and s.strip()]


CLAUSE_LIST = ["Governing Law", "Renewal Term", "Notice Period To Terminate Renewal", "Insurance"]
RULE_DICT = {
    "Governing Law": sentences_with("governed by"),
    "Renewal Term": sentences_with("renews"),
    "Notice Period To Terminate Renewal": sentences_with("notice"),
}


# ============= Steps of a review =============


def upload(client: TestClient, data: bytes, name: str = "msa.docx"):
    """Upload a contract and return the answer."""
    return client.post("/v1/contracts", content=data, headers={"X-File-Name": name})


def wait_for(client: TestClient, contract_id: str, progress: str = "done") -> dict:
    """Return the review once the reading is as far as `progress`."""
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        review = client.get(f"/v1/contracts/{contract_id}").json()
        if review["progress"] == progress:
            return review
        time.sleep(0.01)
    raise AssertionError(f"the contract is {review['progress']}, not {progress}")


def clause_of(review: dict, clause: str) -> dict:
    """Return one clause type of a review."""
    return next(item for item in review["clauses"] if item["clause"] == clause)
