"""Unit tests for the results artifact schema and latency summaries."""

import json
import re
from datetime import UTC, datetime

import pytest

from meridian.common import results
from meridian.common.results import (
    build_result,
    git_sha,
    latency_summary,
    percentile,
    write_result,
)

pytestmark = pytest.mark.unit


def test_build_result_has_the_shared_schema(repo_root):
    moment = datetime(2026, 10, 15, 14, 2, 11, tzinfo=UTC)
    result_dict = build_result(
        "e1_retrieval",
        {"x": 1},
        str(repo_root / "configs" / "index.yaml"),
        notes="n",
        now=moment,
    )
    assert set(result_dict) == {
        "schema_version",
        "run_id",
        "git_sha",
        "timestamp_utc",
        "config_path",
        "config_sha256",
        "environment",
        "metrics",
        "notes",
    }
    assert result_dict["run_id"] == "2026-10-15T14-02-11Z_e1_retrieval"
    assert result_dict["timestamp_utc"] == "2026-10-15T14:02:11Z"
    assert len(result_dict["config_sha256"]) == 64
    assert set(result_dict["environment"]) == {"python", "packages", "hardware"}


def test_write_result_writes_json(tmp_path, repo_root):
    output_path = write_result(
        "e0_test", {"a": 2}, str(repo_root / "configs" / "gate.yaml"), results_dir=tmp_path
    )
    loaded_dict = json.loads(output_path.read_text())
    assert loaded_dict["metrics"] == {"a": 2}


@pytest.mark.parametrize(
    ("changed", "untracked", "expected"),
    [
        ("", "", "abc1234"),
        (" M src/meridian/cli.py", "", "abc1234-dirty"),
        ("", "src/meridian/new.py", "abc1234-dirty"),
    ],
)
def test_code_that_is_not_committed_marks_the_sha(monkeypatch, changed, untracked, expected):
    reply_dict = {"--short": "abc1234", "status": changed, "--show-toplevel": "/repo"}

    def fake_git(*args: str) -> str:
        return next((reply for key, reply in reply_dict.items() if key in args), untracked)

    monkeypatch.setattr(results, "_git", fake_git)
    assert git_sha() == expected


def test_committed_results_name_committed_code(repo_root):
    for path in (repo_root / "results").glob("*.json"):
        assert re.fullmatch(r"[0-9a-f]{7,40}", json.loads(path.read_text())["git_sha"]), path


def test_percentile_interpolates():
    assert percentile([], 0.5) is None
    assert percentile([3.0], 0.95) == 3.0
    assert percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert percentile([0.0, 10.0], 0.95) == pytest.approx(9.5)


def test_latency_summary_handles_empty():
    assert latency_summary([])["count"] == 0
    summary_dict = latency_summary([1.0, 3.0])
    assert summary_dict["mean_s"] == pytest.approx(2.0)
