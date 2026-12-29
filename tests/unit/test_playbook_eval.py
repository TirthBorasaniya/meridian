"""Unit tests for the measurement of the playbook check: the sealed contracts stay closed, written
values are read with care, and every clause is right, wrong, or left to a person."""

import csv
import importlib.util
import json

import pytest
from pydantic import ValidationError

from meridian.common.config import load_config
from meridian.contracts.values import Duration
from meridian.eval.playbook_eval import (
    LEFT,
    RIGHT,
    WRONG,
    MarkedClause,
    PlaybookEvalConfig,
    judge,
    read_marked_clauses,
    run_playbook_eval,
    share_with_interval,
    written_length,
    written_places,
)

pytestmark = pytest.mark.unit

LAW = "Governing Law"
COLUMN = "Governing Law-Answer"


@pytest.fixture
def config(repo_root, tmp_path) -> PlaybookEvalConfig:
    """Return the repository's settings with a small split of three contracts."""
    contract_list = [
        {"title": "ACME_10-K_Supply Agreement", "split": "validation", "group": 1},
        {"title": "BETA_License", "split": "validation", "group": 2},
        {"title": "SEALED_License", "split": "test", "group": 3},
    ]
    split_path = tmp_path / "split.json"
    split_path.write_text(json.dumps({"contracts": contract_list}))
    config = load_config(PlaybookEvalConfig, repo_root / "configs" / "eval" / "playbook.yaml")
    dataset = config.dataset.model_copy(update={"split_path": str(split_path)})
    return config.model_copy(update={"dataset": dataset})


def write_csv(path, config, value_dict: dict[str, dict]):
    """Write the file of the dataset with a row per contract."""
    column_list = ["Filename"] + [
        name for item in config.types for name in (item.clause, item.column)
    ]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, column_list, restval="")
        writer.writeheader()
        for name, row in value_dict.items():
            writer.writerow({"Filename": name, **row})
    return path


def test_the_sealed_contracts_are_never_read(config, tmp_path):
    path = write_csv(
        tmp_path / "a.csv",
        config,
        {
            "ACME_10-K_Supply Agreement.pdf": {LAW: "['the laws of Ohio']", COLUMN: "Ohio"},
            # names in the file differ in small ways
            "BETA_License.PDF'": {LAW: "[]", COLUMN: "Iowa"},
            "SEALED_License.pdf": {LAW: "['the laws of Utah']", COLUMN: "Utah"},
        },
    )
    contracts, companies, clause_dict = read_marked_clauses(
        path, config.dataset.split_path, "validation", config.types
    )
    assert (contracts, companies) == (2, 2)
    assert clause_dict[LAW] == [MarkedClause(("the laws of Ohio",), "Ohio")]
    with pytest.raises(ValidationError):
        PlaybookEvalConfig.model_validate({**config.model_dump(), "split": "test"})


def test_a_missing_contract_stops_the_measurement(config, tmp_path):
    path = write_csv(tmp_path / "a.csv", config, {"BETA_License.pdf": {}})
    with pytest.raises(ValueError, match="1 of 2 contracts"):
        read_marked_clauses(path, config.dataset.split_path, "validation", config.types)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("New York", {"New York"}),
        ("Ontario, Canada", {"Ontario"}),
        ("England; Wales", {"England and Wales"}),
        ("People's Republic of China", {"China"}),
        ("[]", None),
        ("Atlantis", None),
    ],
)
def test_written_places(value, expected):
    assert written_places(value) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("successive 1 year", Duration(1, "year")),
        ("60) days", Duration(60, "day")),
        ("12 Months", Duration(12, "month")),
        ("4 years, 6 months", None),
        ("10 1 years", None),
        ("0.5 year", None),
        ("perpetual", None),
    ],
)
def test_written_lengths(value, expected):
    assert written_length(value) == expected


@pytest.mark.parametrize(
    ("reads", "passage", "value", "expected"),
    [
        ("place", "the laws of Texas", "Texas", RIGHT),
        ("place", "the laws of Texas", "Utah", WRONG),
        ("place", "the laws of Texas or the laws of Utah", "Utah", LEFT),
        ("place", "the laws of Texas", "[***]", None),
        ("notice period", "ninety days' prior notice", "3 months", RIGHT),
        ("notice period", "ten business days' prior notice", "10 days", LEFT),
        ("renewal term", "renews for one year", "2 years", WRONG),
        ("renewal term", "renews for one year", "perpetual", None),
    ],
)
def test_a_clause_is_right_wrong_or_left_to_a_person(reads, passage, value, expected):
    assert judge(reads, MarkedClause((passage,), value)) == expected


def test_no_mistake_in_a_few_clauses_is_no_proof():
    share = share_with_interval(0, 118, 0.95)
    assert (share["value"], share["low"]) == (0.0, 0.0)
    assert share["high"] == pytest.approx(0.0315, abs=0.0005)
    assert share_with_interval(20, 20, 0.95)["low"] == pytest.approx(0.839, abs=0.001)
    # a textbook case: 10 of 50
    middle = share_with_interval(10, 50, 0.95)
    assert (middle["low"], middle["high"]) == pytest.approx((0.112, 0.330), abs=0.001)


def test_the_result_counts_every_clause_and_renders(config, tmp_path):
    path = write_csv(
        tmp_path / "a.csv",
        config,
        {
            "ACME_10-K_Supply Agreement.pdf": {LAW: "['the laws of Ohio']", COLUMN: "Ohio"},
            "BETA_License.pdf": {LAW: "['the laws of Iowa']", COLUMN: "Utah"},
        },
    )
    # a type without a clause has no share
    config = config.model_copy(update={"types": config.types[:1]})
    metrics = run_playbook_eval(config, path)
    law = metrics["types"][LAW]
    assert (law["clauses"], law["right"]["count"], law["wrong"]["count"]) == (2, 1, 1)
    assert law["right"]["low"] <= law["right"]["value"] == 0.5 <= law["right"]["high"]
    spec = importlib.util.spec_from_file_location("render_results", "scripts/render_results.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = {
        "metrics": metrics,
        "run_id": "r",
        "git_sha": "s",
        "config_path": "c",
        "config_sha256": "0" * 64,
        "environment": {"hardware": "h"},
    }
    table = module.render_playbook_values(result)
    assert "| Governing law, the place | 2 | 1, 50.0% (9.5% to 90.5%) | 0, 0.0%" in table
