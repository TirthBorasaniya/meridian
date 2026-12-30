"""Unit tests for the playbook check: the values that are read from a clause, the verdicts, and the
cases that are left to a person."""

import time

import pytest
from pydantic import ValidationError

from meridian.common.config import get_contracts_config, load_config
from meridian.contracts.findings import Finding, Place, State
from meridian.contracts.playbook import Outcome, Playbook, Position, check
from meridian.contracts.values import (
    Duration,
    number_of_words,
    read_lengths,
    read_places,
)

pytestmark = pytest.mark.unit

PLACE_RULE = {"kind": "place", "standard": ["Delaware"], "fallback": ["any US state", "Ontario"]}
NOTICE_RULE = {
    "kind": "length",
    "reads": "notice period",
    "standard_at_most": "60 days",
    "fallback_at_most": "90 days",
}
SIDE = {"reads": "who gives notice against a renewal", "offer_for": ["both"], "otherwise": "x"}


def position(rule: dict | None = None) -> Position:
    text_dict = dict.fromkeys(
        ("clause", "title", "standard", "fallback", "unacceptable", "wording", "if_missing"), "x"
    )
    return Position.model_validate({**text_dict, "rule": rule, "side": SIDE})


def verdict(rule: dict | None, *passage_list: str):
    """Check passages that the model is sure of."""
    text, place_list = "", []
    for passage in passage_list:
        place_list.append(Place(len(text), len(text) + len(passage), True))
        text += passage + "\n"
    return check(position(rule), Finding("x", State.FOUND, tuple(place_list)), text)


# ============= Values =============


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "governed by the laws of the State of New York, without regard to conflicts",
            {"New York"},
        ),
        ("GOVERNED BY THE LAWS OF THE STATE OF  WEST\nVIRGINIA", {"West Virginia"}),
        ("the laws of the United States and of the Commonwealth of Virginia", {"Virginia"}),
        ("the laws of Ontario and the federal laws of Canada", {"Ontario"}),
        ("governed by English law", {"England and Wales"}),
        ("laws of Delaware. The courts of Dallas, Texas have jurisdiction", {"Delaware"}),
        ("under Texas law, and Buyer is a Delaware corporation", {"Texas"}),
        ("the laws of Ohio or the laws of Iowa, as Buyer chooses", {"Ohio", "Iowa"}),
        ("arbitration in Paris, France", set()),
        ("the law of the country where the claim arises", set()),
        ("laws of Arkansas", {"Arkansas"}),
        ("the laws of the United States of America", {"United States"}),
        # a country in the name of a statute is not the one whose law governs
        ("the law of the state of the site and the United States Trademark Act", set()),
        ("any Spanish translation follows the law of Chile", {"Chile"}),
    ],
)
def test_the_place_is_the_one_whose_law_governs(text, expected):
    assert read_places(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "notice at least sixty (60) days prior to the end of the initial two year term",
            {"60 days"},
        ),
        ("ninety days' prior written notice", {"90 days"}),
        ("upon written notice to the other party of not less than 3 months", {"3 months"}),
        ("renews for one (1) year periods unless notice is given 30 days before", {"30 days"}),
        ("30 days' notice by Buyer or 90 days' notice by Seller", {"30 days", "90 days"}),
        ("for a term of five years", set()),
    ],
)
def test_notice_periods(text, expected):
    assert {str(item) for item in read_lengths("notice period", text) or ()} == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "renews for successive one (1) year terms unless notice is given 60 days prior",
            {"1 year"},
        ),
        ("automatic renewals each for a period of five (5) years", {"5 years"}),
        ("extended by one further year", {"1 year"}),
        ("continues on a month-to-month basis", {"1 month"}),
        ("automatic annual renewals thereafter", {"1 year"}),
        (
            "renewable for one (1) year terms for up to another ten (10) years",
            {"1 year", "10 years"},
        ),
        ("The initial term is three (3) years.", set()),
    ],
)
def test_renewal_terms(text, expected):
    assert {str(item) for item in read_lengths("renewal term", text) or ()} == expected


@pytest.mark.parametrize(
    "text",
    [
        "thirty (60) days' prior notice",
        "ten (10) business days' prior notice",
        "one month and fifteen (15) days' prior notice",
    ],
)
def test_a_length_that_is_not_clear_is_not_read(text):
    assert read_lengths("notice period", text) is None


def test_a_length_in_two_units_is_not_cut_short():
    text = "renewed for an additional four (4) years and six (6) months"
    assert read_lengths("renewal term", text) is None


@pytest.mark.parametrize(
    "filler", [" ", "-", "\n", "one ", "1 ", "(", "notice ", "law of the ", "New York "]
)
def test_padded_text_does_not_slow_a_reader_down(filler):
    text = "law, notice of 30" + filler * 5_000 + "days"
    began = time.perf_counter()
    read_places(text)
    for reads in ("notice period", "renewal term"):
        read_lengths(reads, text)
    assert time.perf_counter() - began < 2.0


def test_lengths_in_other_units_compare():
    assert Duration(3, "month").days == Duration(90, "day").days
    assert Duration(12, "month").days == Duration(1, "year").days == Duration(365, "day").days
    assert number_of_words("one hundred and twenty") == 120
    assert number_of_words("forty-five") == 45


# ============= Verdicts =============


@pytest.mark.parametrize(
    ("passage", "outcome", "reason"),
    [
        ("the laws of Delaware", Outcome.STANDARD, "Delaware is on the standard list."),
        ("the laws of Texas", Outcome.FALLBACK, "Texas is on the fallback list (any US state)."),
        ("the laws of Ontario", Outcome.FALLBACK, "Ontario is on the fallback list."),
        ("the laws of Japan", Outcome.UNACCEPTABLE, "Japan is on neither list."),
        ("the applicable law", Outcome.YOU_DECIDE, "No place could be read from this passage."),
    ],
)
def test_places_are_compared_with_the_lists(passage, outcome, reason):
    result = verdict(PLACE_RULE, passage)
    assert (result.outcome, result.reason) == (outcome, reason)


@pytest.mark.parametrize(
    ("passage", "outcome", "reason"),
    [
        ("2 months' prior notice", Outcome.STANDARD, "within the standard limit of 60 days"),
        ("61 days' prior notice", Outcome.FALLBACK, "within the fallback limit of 90 days"),
        ("91 days' prior notice", Outcome.UNACCEPTABLE, "above the fallback limit of 90 days"),
        ("prior notice", Outcome.YOU_DECIDE, "No notice period could be read"),
        ("ten (12) days' prior notice", Outcome.YOU_DECIDE, "in two ways that differ"),
    ],
)
def test_lengths_are_compared_with_the_limits(passage, outcome, reason):
    result = verdict(NOTICE_RULE, passage)
    assert result.outcome == outcome
    assert reason in result.reason


def test_passages_that_disagree_are_left_to_a_person():
    places = verdict(PLACE_RULE, "the laws of Delaware", "the laws of Texas")
    assert places.outcome == Outcome.YOU_DECIDE
    assert places.reason == "The contract names more than one place: Delaware and Texas."
    lengths = verdict(NOTICE_RULE, "90 days' prior notice", "30 days' prior notice")
    assert lengths.reason == "The contract names more than one notice period: 30 days and 90 days."


def test_the_same_value_in_two_passages_is_one_value():
    result = verdict(NOTICE_RULE, "1 month's prior notice", "30 days' prior notice")
    assert result.outcome == Outcome.STANDARD


def test_only_sure_passages_decide():
    text = "the laws of Delaware\nthe laws of Japan"
    split = text.index("\n")
    both = (Place(0, split, True), Place(split + 1, len(text), False))
    assert check(position(PLACE_RULE), Finding("x", State.FOUND, both), text).outcome == "standard"
    unsure = Finding("x", State.UNSURE, both[1:])
    assert check(position(PLACE_RULE), unsure, text).outcome == Outcome.YOU_DECIDE


@pytest.mark.parametrize(
    ("finding", "outcome"),
    [
        (Finding("x", State.NOT_FOUND), Outcome.CONFIRM_MISSING),
        (Finding("x", State.WAITING), Outcome.WAITING),
        (Finding("x", State.UNSURE, o_misquoted=True), Outcome.YOU_DECIDE),
        (Finding("x", State.FOUND, (Place(0, 1, True),)), Outcome.YOU_DECIDE),
    ],
)
def test_nothing_is_decided_without_a_rule_or_a_sure_passage(finding, outcome):
    assert check(position(), finding, "text").outcome == outcome


# ============= Playbook file =============


def test_the_sample_playbook_has_a_position_for_every_checked_type(repo_root):
    playbook = load_config(Playbook, repo_root / "configs" / get_contracts_config().playbook)
    for clause in get_contracts_config().clauses:
        assert playbook.position_for(clause).wording
    with pytest.raises(ValueError, match="no position"):
        playbook.position_for("Exclusivity")


@pytest.mark.parametrize(
    ("rule", "message"),
    [
        ({**PLACE_RULE, "standard": ["Delawere"]}, "unknown places: Delawere"),
        ({**NOTICE_RULE, "standard_at_most": "two months"}, 'write a length such as "60 days"'),
        ({**NOTICE_RULE, "fallback_at_most": "30 days"}, "must not be below"),
        ({"kind": "amount"}, "kind"),
    ],
)
def test_a_mistake_in_a_rule_is_named(rule, message):
    with pytest.raises(ValidationError, match=message):
        position(rule)


def test_a_wording_about_a_right_names_its_side(repo_root):
    item = position().model_dump()
    with pytest.raises(ValidationError, match="for whose right or duty"):
        Position.model_validate({**item, "side": None})
    # nobody owns the law of a place
    assert Position.model_validate({**item, "side": None, "rule": PLACE_RULE}).side is None
    for mistake in ({"reads": "who pays"}, {"offer_for": []}, {"offer_for": ["us"]}):
        with pytest.raises(ValidationError):
            Position.model_validate({**item, "side": {**SIDE, **mistake}})


def test_a_clause_type_has_one_position():
    item = position().model_dump()
    with pytest.raises(ValidationError, match="two positions"):
        Playbook.model_validate({"version": 1, "name": "x", "positions": [item, item]})
