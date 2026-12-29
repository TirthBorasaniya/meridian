"""The released clause model against the finished searches in its own folder.

Needs the model folder and the `contracts` extra:
`MERIDIAN_CLAUSE_MODEL=<folder> pytest -m slow tests/integration/test_clause_model.py`
"""

import hashlib
import json
import math
import os
from pathlib import Path

import pytest

from meridian.contracts.clause_model import (
    LlamaClauseModel,
    Reply,
    clause_prompt,
    cut_windows,
    quote_chance,
)
from meridian.contracts.findings import Answer, State, finding_of

pytestmark = pytest.mark.slow

CLAUSE_LIST = ["Governing Law", "Renewal Term", "Anti-Assignment", "Cap On Liability", "Insurance"]
ASKED_COUNT = 4


@pytest.fixture(scope="module")
def folder() -> Path:
    value = os.environ.get("MERIDIAN_CLAUSE_MODEL", "")
    if not value:
        pytest.skip("MERIDIAN_CLAUSE_MODEL is not set")
    return Path(value).expanduser()


@pytest.fixture(scope="module")
def model(folder) -> LlamaClauseModel:
    pytest.importorskip("llama_cpp")
    return LlamaClauseModel(folder, threads=8)


@pytest.fixture(scope="module")
def saved(folder) -> dict:
    return json.loads((folder / "bundle.json").read_text(encoding="utf-8"))


def saved_reply(row: dict) -> Reply:
    """Return a saved answer in the form of a new one."""
    none = [value for token, value in row["first"].items() if token.strip() == "[]"]
    probability = min(1.0, sum(math.exp(value) for value in none))
    return Reply(row["answer"], row["mean_logprob"], row["min_logprob"], probability)


def test_the_saved_answers_give_the_finished_searches(model, saved):
    release = model.release
    for example in saved["examples"]:
        text = example["text"]
        window_list = cut_windows(text, model.offsets(text), release.windows)
        for clause in CLAUSE_LIST:
            answer_list = []
            for start, end in window_list:
                prompt = clause_prompt(text[start:end], clause, release.questions[clause])
                # a missing key means that the windows or the prompt differ
                row = saved["answers"][hashlib.sha256(prompt.encode()).hexdigest()]
                chance = quote_chance(saved_reply(row), release.abstain)
                threshold = release.abstain.threshold
                answer_list.append(Answer(clause, (start, end), row["answer"], chance, threshold))
            finding = finding_of(text, clause, answer_list, len(window_list))
            expected = example["result"]["findings"][clause]
            sure_list = [[place.start, place.end] for place in finding.place_list if place.o_sure]
            assert sure_list == expected["spans"]
            assert (finding.state == State.UNSURE) == (expected["unsure"] and not expected["spans"])


def test_the_model_gives_its_saved_answers(model, saved):
    text = saved["examples"][0]["text"]
    start, end = cut_windows(text, model.offsets(text), model.release.windows)[0]
    for clause in CLAUSE_LIST[:ASKED_COUNT]:
        prompt = clause_prompt(text[start:end], clause, model.release.questions[clause])
        expected = saved_reply(saved["answers"][hashlib.sha256(prompt.encode()).hexdigest()])
        reply = model.answer(prompt, lambda: False)
        assert reply.text == expected.text
        assert reply.mean_logprob == pytest.approx(expected.mean_logprob, abs=0.02)
