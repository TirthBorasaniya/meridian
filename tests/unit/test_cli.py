"""Unit tests for the command-line parser."""

import pytest

from meridian.cli import COMMAND_LIST, PARKED_PATH_LIST, build_parser, is_parked

pytestmark = pytest.mark.unit


def test_parser_accepts_every_registered_command():
    parser = build_parser()
    for command_path, handler, _help, _adder in COMMAND_LIST:
        argv = list(command_path)
        if command_path == ("index", "switch"):
            argv.append("meridian_v2")
        if command_path == ("release", "runlog"):
            argv += ["--exit-code", "0", "--run-id", "1", "--started-utc", "2026-10-14T00:00:00Z"]
        args = parser.parse_args(argv)
        assert args.handler == handler


def test_parked_parts_are_labeled_and_the_measured_search_is_not():
    path_list = [command_path for command_path, *_rest in COMMAND_LIST]
    for parked_path in PARKED_PATH_LIST:
        assert any(path[: len(parked_path)] == parked_path for path in path_list), parked_path
    parked_set = {path for path in path_list if is_parked(path)}
    assert ("embedder", "train") in parked_set
    assert not parked_set & {("eval", "papers"), ("backfill",), ("index", "build"), ("serve",)}
    assert build_parser().parse_args(["scheduler"]).o_parked is True
    assert build_parser().parse_args(["eval", "papers"]).o_parked is False


def test_paper_search_uses_the_dev_questions_by_default():
    args = build_parser().parse_args(["eval", "papers"])
    assert args.split == "dev"
    assert args.o_open_test is False


def test_ingest_defaults_to_last_success():
    args = build_parser().parse_args(["ingest"])
    assert args.since == "last_success"
    assert args.o_skip_gate is False
