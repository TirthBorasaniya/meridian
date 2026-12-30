"""Unit tests for another value in the words of a contract: the place of the law and lengths of
time, in the style of the passage and without any other change."""

import pytest

from meridian.contracts.values import (
    Duration,
    mentions,
    number_of_words,
    with_length,
    with_place,
    words_of_number,
)

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("under the laws of the State of California.", "under the laws of the State of Delaware."),
        ("UNDER THE LAWS OF THE STATE OF TEXAS", "UNDER THE LAWS OF THE STATE OF DELAWARE"),
        ("by  the laws\nof the state of  Ohio", "by  the laws\nof the state of  Delaware"),
        ("Nevada law applies.", "Delaware law applies."),
        (
            "the laws of the Commonwealth of Virginia apply",
            "the laws of the State of Delaware apply",
        ),
        ("the laws of the District of Columbia", "the laws of the State of Delaware"),
        # a court stays where it is
        (
            "the laws of Texas apply, and the courts of Austin, Texas have jurisdiction",
            "the laws of Delaware apply, and the courts of Austin, Texas have jurisdiction",
        ),
        # what happened somewhere stays true
        ("This contract was made in the State of California under its laws.", None),
        # another country has other courts and other statutes around its name
        ("This contract is governed by the laws of Ontario, Canada.", None),
    ],
)
def test_only_the_place_of_the_law_changes(text, expected):
    old_dict = {"california": "California", "texas": "Texas", "ohio": "Ohio", "nevada": "Nevada",
                "virginia": "Virginia", "columbia": "District of Columbia",
                "ontario": "Ontario"}  # fmt: skip
    old = next(place for word, place in old_dict.items() if word in text.lower())
    assert with_place(text, old, "Delaware") == expected


@pytest.mark.parametrize(
    ("reads", "text", "limit", "expected"),
    [
        ("notice period", "at least ninety (90) days before", (60, "day"),
         "at least sixty (60) days before"),
        ("notice period", "upon 180 days' prior notice", (60, "day"), "upon 60 days' prior notice"),
        ("notice period", "Six (6) months prior notice", (60, "day"),
         "Sixty (60) days prior notice"),
        ("notice period", "one month's notice", (14, "day"), "fourteen days' notice"),
        ("notice period", "a 90-day notice", (60, "day"), "a 60-day notice"),
        ("notice period", "NINETY DAYS PRIOR NOTICE", (60, "day"), "SIXTY DAYS PRIOR NOTICE"),
        ("notice period", "ninety (90) calendar days before", (60, "day"),
         "sixty (60) calendar days before"),
        # nobody writes "calendar months"
        ("notice period", "ninety (90) calendar days before", (2, "month"), None),
        ("renewal term", "successive two (2) year terms", (12, "month"),
         "successive twelve (12) month terms"),
        ("renewal term", "renews for one (1) year", (6, "month"), "renews for six (6) months"),
        ("renewal term", "for successive five-year periods", (12, "month"),
         "for successive twelve-month periods"),
        # the notice period in the same sentence is not the renewal term
        ("renewal term", "renews for two years unless 90 days before", (12, "month"),
         "renews for twelve months unless 90 days before"),
        # there is no number to replace
        ("renewal term", "renews from year to year", (6, "month"), None),
    ],
)  # fmt: skip
def test_a_length_keeps_the_style_of_the_contract(reads, text, limit, expected):
    assert with_length(text, reads, Duration(*limit)) == expected


def test_numbers_in_words_read_back():
    assert [number_of_words(words_of_number(n)) for n in range(1, 1000)] == list(range(1, 1000))


@pytest.mark.parametrize(
    ("text", "value", "expected"),
    [
        ("within three (3) months of the notice", Duration(90, "day"), True),
        ("within three (3) months of the notice", Duration(60, "day"), False),
        ("the courts of Austin, Texas", "Texas", True),
        ("the courts of Austin, Texas", "Ohio", False),
    ],
)
def test_a_value_is_found_whatever_it_is_said_for(text, value, expected):
    assert mentions(text, value) is expected
