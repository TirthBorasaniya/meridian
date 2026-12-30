"""Unit tests for the measurement of tracked changes: it undoes them without the writer's code, sees
damage that the writer would not see, and works only on the contracts that it names."""

import importlib.util
import io
import random
import zipfile

import pytest

from meridian.common.config import load_config
from meridian.contracts import word_changes
from meridian.contracts.document import read_contract
from meridian.eval.word_eval import (
    MAIN_PART,
    WordEvalConfig,
    check_file,
    fetch_contracts,
    is_undone,
    random_edits,
    run_word_eval,
)
from tests.contract_files import numbered, paragraph, word_file

pytestmark = pytest.mark.unit

FOREIGN = '<w:ins w:id="1" w:author="Other" w:date="2026-01-01T00:00:00Z">'
CONTRACT = word_file(
    "".join(numbered(f"Clause {n}. The Supplier shall do thing {n}. It is due.", 0) for n in "123")
    + f"<w:p><w:r><w:rPr><w:b/></w:rPr><w:t>Bold words here.</w:t></w:r>{FOREIGN}<w:r><w:t> Added."
    "</w:t></w:r></w:ins></w:p>" + paragraph("The end of it all.")
)


@pytest.fixture
def config(repo_root, tmp_path) -> WordEvalConfig:
    """Return the repository's settings with one contract in a folder of the test."""
    config = load_config(WordEvalConfig, repo_root / "configs" / "eval" / "word_changes.yaml")
    dataset = config.dataset.model_copy(update={"tasks": ["a"], "data_dir": str(tmp_path)})
    (tmp_path / "redline-a.docx").write_bytes(CONTRACT)
    return config.model_copy(update={"dataset": dataset})


def replaced(data: bytes, old: str, new: str, name: str = MAIN_PART) -> bytes:
    """Return a file with other words in one part."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as source, zipfile.ZipFile(buffer, "w") as target:
        for item in source.namelist():
            content = source.read(item)
            if item == name:
                assert old.encode() in content
                content = content.replace(old.encode(), new.encode(), 1)
            target.writestr(item, content)
    return buffer.getvalue()


def test_random_edits_are_undone_to_the_original():
    for seed in range(40):
        result = check_file("a", CONTRACT, seed, 5)
        assert (result.edits, result.tracked + result.commented) == (5, 5)
        assert result.o_written and result.o_foreign_changes
        assert result.o_undone and result.o_other_parts_same


def test_random_edits_do_not_overlap_and_repeat():
    document = read_contract(CONTRACT, 100_000, 10)
    edit_list = random_edits(document, random.Random(1), 6)
    assert edit_list == random_edits(document, random.Random(1), 6)
    assert not any(a.overlaps(b) for i, a in enumerate(edit_list) for b in edit_list[i + 1 :])


def test_damage_outside_of_the_changes_is_seen():
    text = read_contract(CONTRACT, 100_000, 10).text
    start = text.index("thing 1")
    edit = word_changes.Edit(start, start + 7, "everything")
    item = word_changes.NamedEdit(edit, "Rule")
    moment = word_changes.datetime(2026, 1, 1, tzinfo=word_changes.UTC)
    changed = word_changes.write_changes(CONTRACT, [item], "Ana", moment).data
    assert is_undone(CONTRACT, changed) == (True, True)
    # a format is lost, a word changes without a mark, and somebody else's change becomes ours
    for old, new in (
        ("<w:rPr><w:b/></w:rPr>", ""),
        ("The end of it all.", "The end of all."),
        ('w:author="Other"', 'w:author="Ana"'),
    ):
        assert is_undone(CONTRACT, replaced(changed, old, new)) == (False, True)
    styles = replaced(changed, "</w:styles>", "<w:style/></w:styles>", "word/styles.xml")
    assert is_undone(CONTRACT, styles) == (True, False)


def test_a_contract_that_cannot_be_written_counts_as_such(monkeypatch):
    monkeypatch.setattr(word_changes, "changed_text", lambda *_: "something else")
    result = check_file("a", CONTRACT, 1, 3)
    assert (result.edits, result.tracked, result.o_written, result.o_undone) == (3, 0, False, False)


def test_only_the_named_files_are_used(config, tmp_path):
    with pytest.raises(ValueError, match="SHA-256"):
        fetch_contracts(config.dataset, tmp_path)


def test_the_metrics_reach_the_readme(config, repo_root):
    metrics = run_word_eval(config, {"a": CONTRACT, "b": CONTRACT})
    assert (metrics["contracts"], metrics["edits"], metrics["undone_to_the_original"]) == (2, 24, 2)
    path = repo_root / "scripts" / "render_results.py"
    spec = importlib.util.spec_from_file_location("render_results", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    table = module.render_word_changes(
        {
            "metrics": metrics,
            "run_id": "r",
            "git_sha": "g",
            "config_path": "c",
            "config_sha256": "0" * 12,
            "environment": {"hardware": "h"},
        }
    )
    assert "| Rejecting the changes gives the original | 2 of 2 |" in table
