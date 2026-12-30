"""Unit tests for the data of the public demo page: it says what the program says now, and nothing
private is in it."""

import importlib.util
import json

import pytest

from meridian.common.config import load_config
from meridian.contracts.document import PARAGRAPH_BREAK, ContractDocument, Paragraph
from meridian.contracts.findings import Finding, Place
from meridian.contracts.parties import Parties, all_names, fill_names
from meridian.contracts.playbook import check
from meridian.contracts.review import Progress, Review
from meridian.contracts.suggestions import propose

pytestmark = pytest.mark.unit


@pytest.fixture
def demo(repo_root) -> dict:
    return json.loads((repo_root / "web/demo/review.json").read_text(encoding="utf-8"))


@pytest.fixture
def config(repo_root):
    spec = importlib.util.spec_from_file_location("demo", repo_root / "scripts/export_demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return load_config(module.DemoConfig, repo_root / module.DEFAULT_CONFIG_PATH)


def test_the_demo_is_a_finished_review_of_committed_code(demo, config):
    review = Review.model_validate(demo["review"])
    assert review.model_dump(mode="json") == demo["review"]
    assert review.progress == Progress.DONE
    assert demo["source"] == config.source.model_dump()
    assert (review.parties.we, review.parties.they) == (config.contract.we, config.contract.they)
    assert "dirty" not in demo["made"]["commit"]
    # the file names no user of a computer, and nobody has decided anything yet
    assert review.file.author == "Reviewer"
    assert all(clause.decision is None for clause in review.clauses)


def test_the_demo_says_what_the_rules_say_now(demo, playbook):
    """After a change of the rules or the playbook, `make demo-data` writes the review again."""
    review = Review.model_validate(demo["review"])
    assert review.playbook_version == playbook.version
    text, paragraph_list = "", []
    for item in review.paragraphs:
        text += PARAGRAPH_BREAK if text else ""
        start = len(text)
        text += "".join(piece.text for piece in item.pieces)
        paragraph_list.append(Paragraph(start=start, end=len(text), page=item.page))
    document = ContractDocument(kind="pdf", text=text, paragraphs=paragraph_list)
    parties = Parties(review.parties.we, review.parties.they)
    for clause in review.clauses:
        place_list = []
        for place in clause.places:
            start = int(place.id.split("-")[1])
            assert text[start : start + len(place.quote)] == place.quote
            place_list.append(Place(start, start + len(place.quote), place.sure))
        position = playbook.position_for(clause.clause)
        finding = Finding(clause.clause, clause.state, tuple(place_list))
        verdict = check(position, finding, text)
        assert (verdict.outcome, verdict.reason) == (clause.outcome, clause.reason)
        proposal = propose(position, finding, verdict, document, all_names(text, parties))
        assert proposal is not None
        assert proposal.refusal == clause.refusal
        offered = fill_names(proposal.edit.text, parties) if proposal.o_suggested else None
        assert offered == (clause.suggestion.text if clause.suggestion else None)
