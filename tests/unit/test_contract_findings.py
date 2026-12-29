"""Unit tests for finding clauses: the prompt and windows of the released model, the confidence
rule, and findings that show only what stands in the contract."""

import hashlib
import json

import pytest
from pydantic import ValidationError

from meridian.contracts.clause_model import (
    ClauseRelease,
    Reply,
    SureRule,
    WindowSettings,
    clause_prompt,
    cut_windows,
    parse_quotes,
    quote_chance,
    read_release,
)
from meridian.contracts.findings import Answer, Place, State, find_quote, finding_of
from tests.contract_fakes import QUESTION, RELEASE, RULE

pytestmark = pytest.mark.unit

TEXT = "The law of New York applies.\nThe  law of\tNew York applies. Term: one year."
WHOLE = (0, len(TEXT))


def answer(quote_list, chance: float = 0.9, window=WHOLE) -> Answer:
    text = quote_list if isinstance(quote_list, str) else json.dumps(quote_list)
    return Answer("Governing Law", window, text, chance, threshold=0.5)


def find(*answer_list: Answer, windows: int = 1):
    return finding_of(TEXT, "Governing Law", answer_list, windows)


# ============= Prompt and windows =============


def test_the_prompt_is_the_one_the_model_was_scored_with():
    text = "This Agreement is governed by the laws of the State of New York.\nIt renews every year."
    prompt = clause_prompt(text, "Governing Law", QUESTION)
    # fingerprint from the training repository; another wording would void the model's scores
    fingerprint = hashlib.sha256(prompt.encode()).hexdigest()
    assert fingerprint.startswith("88c38269ccd765c87073b5e8dc6039ea")  # pragma: allowlist secret


def test_windows_overlap_and_cover_the_text():
    text = " abcdefghij "
    offset_list = [(index, index + 1) for index in range(1, 11)]
    settings = WindowSettings(tokens=6, overlap=2)
    assert cut_windows(text, offset_list, settings) == [(0, 7), (5, 12)]
    assert cut_windows(text, offset_list[:6], settings) == [(0, 12)]
    assert cut_windows(text, [], settings) == [(0, 12)]


# ============= Model folder =============


def test_a_release_is_read_without_the_parts_that_are_not_needed(tmp_path):
    description = {**RELEASE, "examples": [], "answers": {}}
    (tmp_path / "bundle.json").write_text(json.dumps(description))
    release = read_release(tmp_path)
    assert release.windows.tokens == RELEASE["windows"]["tokens"]
    assert release.abstain is not None and release.abstain.threshold == RULE["threshold"]


@pytest.mark.parametrize(
    "change",
    [
        {"file": "../model.gguf"},
        {"abstain": {**RULE, "confidence": {**RULE["confidence"], "features": ["length"]}}},
    ],
)
def test_a_release_that_does_not_fit_is_refused(change):
    with pytest.raises(ValidationError):
        ClauseRelease.model_validate({**RELEASE, **change})


def test_the_chance_falls_when_the_model_was_close_to_answering_none():
    rule = SureRule.model_validate(RULE)
    sure = quote_chance(Reply('["x"]', -0.01, -0.1, 0.001), rule)
    torn = quote_chance(Reply('["x"]', -0.01, -0.1, 0.9), rule)
    assert 0.0 < torn < rule.threshold < sure < 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ('["a", "b"]', ["a", "b"]),
        ("[]", []),
        ('["a", 3]', None),
        ('["  "]', None),
        ('{"a": 1}', None),
        ("New York law applies", None),
        ('["cut off', None),
    ],
)
def test_only_a_list_of_texts_is_an_answer(text, expected):
    assert parse_quotes(text) == expected


# ============= Quotes =============


def test_a_quote_is_found_wherever_its_words_stand():
    assert [TEXT[a:b] for a, b in find_quote("The law of New York applies.", TEXT)] == [
        "The law of New York applies.",
        "The  law of\tNew York applies.",
    ]
    assert find_quote("the law of New York applies.", TEXT) == []
    assert find_quote("a.b", "axb") == []
    assert find_quote(" ", TEXT) == []


def test_a_short_quote_does_not_match_inside_a_longer_word():
    assert find_quote("term", "determine the term") == [(14, 18)]
    # a window can start in the middle of a word, so a cut quote still counts
    assert find_quote("ermine", "determine") == [(3, 9)]


# ============= Findings =============


def test_a_sure_quote_is_found_with_its_places():
    finding = find(answer(["The law of New York applies."]))
    assert finding.state == State.FOUND
    assert finding.place_list == (Place(0, 28, True), Place(29, 58, True))


def test_an_unsure_quote_is_shown_as_unsure_and_never_hidden():
    finding = find(answer(["Term: one year."], chance=0.2))
    assert finding.state == State.UNSURE
    assert [TEXT[p.start : p.end] for p in finding.place_list] == ["Term: one year."]
    assert not finding.place_list[0].o_sure


def test_text_that_is_not_in_the_contract_is_never_a_place():
    finding = find(answer(["The law of Texas applies."]))
    assert (finding.state, finding.place_list, finding.o_misquoted) == (State.UNSURE, (), True)


def test_one_invented_quote_makes_the_whole_answer_unsure():
    finding = find(answer(["Term: one year.", "The law of Texas applies."]))
    assert finding.state == State.UNSURE
    assert [p.o_sure for p in finding.place_list] == [False]


def test_an_answer_that_is_no_list_is_reported():
    assert find(answer("I think it is New York")).o_misquoted


def test_places_of_overlapping_windows_are_joined_and_sure_ones_win():
    split = TEXT.index("Term")
    finding = find(
        answer(["Term: one"], window=(0, split + 9)),
        answer(["one year."], window=(split, len(TEXT))),
        answer(["Term: one year."], chance=0.1),
        windows=3,
    )
    assert finding.place_list == (Place(split, len(TEXT), True),)


def test_nothing_is_not_found_before_every_window_is_read():
    assert find(answer([]), windows=2).state == State.WAITING
    assert find(answer([]), answer([]), windows=2).state == State.NOT_FOUND
