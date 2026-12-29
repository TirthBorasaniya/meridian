"""The playbook check against the values that people wrote down for the clauses of CUAD.

For three clause types a rule reads a value from the passage: the place whose law governs, the
notice period against a renewal, and the length of a renewal. CUAD holds the passages that people
marked and the value in their words. The passages are those of people, so the result describes the
rules and not the clause model.
"""

import ast
import csv
import json
import logging
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from meridian.common.config import VersionedConfig, load_config
from meridian.common.results import DIRTY_SUFFIX, git_sha, write_result
from meridian.contracts.playbook import lengths_in, places_in
from meridian.contracts.values import CANONICAL_DICT, Duration, without_parents_of
from meridian.eval.paper_search import BootstrapConfig, interval, paper_weights
from meridian.eval.qasper import DownloadConfig, fetch_archive

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_CONFIG_PATH = "configs/eval/playbook.yaml"
RIGHT, WRONG, LEFT = "right", "wrong", "left_to_a_person"
OUTCOME_LIST = (RIGHT, LEFT, WRONG)
NAME_PATTERN = re.compile(r"[^a-z0-9]+")
PLACE_PREFIX_PATTERN = re.compile(r"^(?:the |republic of |people's republic of )")
LENGTH_PATTERN = re.compile(r"(\d+)\)?\s*(day|week|month|year)s?\b")


# ============= Config =============


class CuadConfig(BaseModel):
    """The published file and the split of its contracts."""

    model_config = ConfigDict(extra="forbid")

    name: str
    license: str
    data_dir: str
    file: DownloadConfig
    split_path: str


class ValueTypeConfig(BaseModel):
    """A clause type whose value a rule reads."""

    model_config = ConfigDict(extra="forbid")

    clause: str
    reads: Literal["place", "notice period", "renewal term"]
    column: str


class PlaybookEvalConfig(VersionedConfig):
    """configs/eval/playbook.yaml."""

    dataset: CuadConfig
    # the test contracts are not a choice
    split: Literal["train", "validation"]
    types: list[ValueTypeConfig]
    bootstrap: BootstrapConfig
    output: str


# ============= Data =============


@dataclass(frozen=True)
class MarkedClause:
    """The passages that people marked for one clause type, and the value they wrote down."""

    group: int
    passage_list: tuple[str, ...]
    value: str


def _name_key(name: str) -> str:
    """Return a file name or title without case, punctuation, and file type."""
    return NAME_PATTERN.sub("", name.lower()).removesuffix("pdf")


def _passages(cell: str) -> tuple[str, ...]:
    """Return the passages of a cell, which is written as a Python list or as one text."""
    if cell.strip().startswith("["):
        try:
            value = ast.literal_eval(cell.strip())
        except (ValueError, SyntaxError):
            return (cell,)
        return tuple(str(item) for item in value)
    return (cell,) if cell.strip() else ()


def read_marked_clauses(
    csv_path: Path, split_path: str | Path, split: str, type_list: list[ValueTypeConfig]
) -> tuple[int, dict[str, list[MarkedClause]]]:
    """
    Return the number of contracts and the marked clauses with a value, per clause type.

    Rows of other splits are dropped before anything in them is looked at.
    """
    contract_list = json.loads(Path(split_path).read_text(encoding="utf-8"))["contracts"]
    group_dict = {
        _name_key(item["title"]): item["group"] for item in contract_list if item["split"] == split
    }
    csv.field_size_limit(sys.maxsize)
    with open(csv_path, encoding="utf-8", newline="") as handle:
        row_list = [
            row for row in csv.DictReader(handle) if _name_key(row["Filename"]) in group_dict
        ]
    if len(row_list) != len(group_dict):
        raise ValueError(f"{len(row_list)} of {len(group_dict)} contracts are in {csv_path}")
    clause_dict: dict[str, list[MarkedClause]] = {item.clause: [] for item in type_list}
    for row in row_list:
        for item in type_list:
            passage_list, value = _passages(row[item.clause]), row[item.column].strip()
            if passage_list and value:
                group = group_dict[_name_key(row["Filename"])]
                clause_dict[item.clause].append(MarkedClause(group, passage_list, value))
    return len(row_list), clause_dict


# ============= Values =============


def written_places(value: str) -> set[str] | None:
    """Return the places that a person wrote down, or None when one of them is not known."""
    place_set = set()
    for part in re.split(r"[;,]", value):
        name = PLACE_PREFIX_PATTERN.sub("", " ".join(part.lower().split()))
        place = CANONICAL_DICT.get(name)
        if place is None:
            return None
        place_set.add(place)
    return without_parents_of(place_set)


def written_length(value: str) -> Duration | None:
    """Return the length of time that a person wrote down, or None when it is not exactly one."""
    match_list = LENGTH_PATTERN.findall(value.lower())
    if len(match_list) != 1 or len(re.findall(r"\d+", value)) != 1:
        return None
    return Duration(int(match_list[0][0]), match_list[0][1])


def judge(reads: str, clause: MarkedClause) -> str | None:
    """
    Compare the value that the playbook check reads with the written one.

    Returns
    -------
    outcome : str or None
        `RIGHT`, `WRONG`, or `LEFT` when the check finds no value or several. None when the written
        value is not one plain value, so that there is nothing to compare with.
    """
    passage_list = list(clause.passage_list)
    if reads == "place":
        expected_set = written_places(clause.value)
        if not expected_set:
            return None
        place_set = places_in(passage_list)
        if len(place_set) != 1:
            return LEFT
        return RIGHT if place_set == expected_set else WRONG
    expected = written_length(clause.value)
    if expected is None:
        return None
    length_dict = lengths_in(
        "notice period" if reads == "notice period" else "renewal term", passage_list
    )
    if length_dict is None or len(length_dict) != 1:
        return LEFT
    return RIGHT if expected.days in length_dict else WRONG


# ============= Evaluation =============


def summarize(judged_list: list[tuple[int, str]], bootstrap: BootstrapConfig) -> dict:
    """Return counts and rates with intervals; `judged_list` holds a group and an outcome each."""
    counter = Counter(outcome for _, outcome in judged_list)
    weight_matrix = paper_weights([str(group) for group, _ in judged_list], bootstrap)
    return {
        "clauses": len(judged_list),
        **{
            outcome: {
                "count": counter[outcome],
                **interval(
                    np.array([float(found == outcome) for _, found in judged_list]),
                    weight_matrix,
                    bootstrap.confidence,
                ),
            }
            for outcome in OUTCOME_LIST
        },
    }


def run_playbook_eval(config: PlaybookEvalConfig, csv_path: Path) -> dict:
    """Return the metrics block."""
    contract_count, clause_dict = read_marked_clauses(
        csv_path, config.dataset.split_path, config.split, config.types
    )
    type_dict: dict[str, dict] = {}
    all_list: list[tuple[int, str]] = []
    for item in config.types:
        outcome_list = [
            (clause.group, judge(item.reads, clause)) for clause in clause_dict[item.clause]
        ]
        judged_list = [(group, outcome) for group, outcome in outcome_list if outcome is not None]
        all_list += judged_list
        type_dict[item.clause] = {
            **summarize(judged_list, config.bootstrap),
            "without_one_plain_value": len(outcome_list) - len(judged_list),
        }
    return {
        "dataset": {
            "name": config.dataset.name,
            "license": config.dataset.license,
            "split": config.split,
            "file_sha256": config.dataset.file.sha256,
            "contracts": contract_count,
        },
        "types": type_dict,
        "all": summarize(all_list, config.bootstrap),
        "bootstrap": config.bootstrap.model_dump(),
    }


def cli_eval(args) -> int:
    """`meridian eval playbook`: measure the playbook check and write the results file."""
    config_path = args.config or DEFAULT_CONFIG_PATH
    config = load_config(PlaybookEvalConfig, config_path)
    if git_sha().endswith(DIRTY_SUFFIX):
        raise SystemExit("commit the code first, so that the result names the code behind it")
    csv_path = fetch_archive(config.dataset.file, args.data_dir or config.dataset.data_dir)
    metrics = run_playbook_eval(config, csv_path)
    for name, summary in {**metrics["types"], "all": metrics["all"]}.items():
        counts = ", ".join(f"{summary[outcome]['count']} {outcome}" for outcome in OUTCOME_LIST)
        print(f"{name}: {summary['clauses']} clauses, {counts}")
    print(
        write_result(
            config.output,
            metrics,
            config_path,
            notes=(
                "The passages are those that people marked, so this measures the rules of the "
                "playbook check and not the clause model. A clause is left to a person when the "
                "check reads no value or several. Intervals resample groups of contracts from one "
                "company."
            ),
        )
    )
    return 0
