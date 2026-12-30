"""Tracked changes in public Word contracts: written, undone, and compared with the original.

Random edits go into every contract of a benchmark, most of which hold tracked changes of other
people already. The changes are then undone here, with another XML parser and without any code of
the writer, and what is left has to be the original. The benchmark's answers are not used.
"""

import hashlib
import io
import json
import logging
import random
import zipfile
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from xml.etree import ElementTree

import httpx
from pydantic import BaseModel, ConfigDict, Field

from meridian.common.config import VersionedConfig, load_config
from meridian.common.results import DIRTY_SUFFIX, git_sha, write_result
from meridian.contracts.document import ContractDocument
from meridian.contracts.edits import Edit
from meridian.contracts.word import open_word
from meridian.contracts.word_changes import NamedEdit, UnwritableError, write_changes
from meridian.contracts.word_numbers import W

logger = logging.getLogger(__name__)

# ============= Constants =============

DEFAULT_CONFIG_PATH = "configs/eval/word_changes.yaml"
DOWNLOAD_TIMEOUT_S = 60.0
MOMENT = datetime(2026, 1, 1, tzinfo=UTC)
SPACE_ATTRIBUTE = "{http://www.w3.org/XML/1998/namespace}space"
MAIN_PART = "word/document.xml"
# parts that change when a file gets its first comment
COMMENT_PART_SET = {"word/comments.xml", "word/_rels/document.xml.rels", "[Content_Types].xml"}
COMMENT_MARK_SET = {
    f"{W}{name}" for name in ("commentRangeStart", "commentRangeEnd", "commentReference")
}
CHANGE_TAG_SET = {f"{W}ins", f"{W}del"}
# new words with characters that XML or Word treat in a special way
NEW_TEXT_LIST = ["Delaware", 'A & B, <b> and "C"', "sixty (60) days\twith a tab", "Ünï\nnew line"]
NEW_PARAGRAPH = 'New clause. It has <marks> & "quotes".\nAnd a second paragraph.'


# ============= Config =============


class WordDatasetConfig(BaseModel):
    """The contracts, one file per task, and one checksum over all of them."""

    model_config = ConfigDict(extra="forbid")

    name: str
    license: str
    # address of a file, with {task} in it
    url: str
    data_dir: str
    sha256: str
    tasks: list[str] = Field(min_length=1)


class WordEvalConfig(VersionedConfig):
    """configs/eval/word_changes.yaml."""

    dataset: WordDatasetConfig
    seed: int
    edits_per_file: int = Field(gt=0)
    output: str


# ============= Contracts =============


def fetch_contracts(config: WordDatasetConfig, data_dir: str | Path) -> dict[str, bytes]:
    """
    Return the file of every task, downloading those that are missing.

    Raises
    ------
    ValueError
        If the files are not the ones that the checksum belongs to.
    """
    folder, digest = Path(data_dir), hashlib.sha256()
    folder.mkdir(parents=True, exist_ok=True)
    data_dict = {}
    for task in config.tasks:
        path = folder / f"redline-{task}.docx"
        if not path.exists():
            logger.info("downloading contract", extra={"task": task})
            address = config.url.format(task=task)
            response = httpx.get(address, timeout=DOWNLOAD_TIMEOUT_S, follow_redirects=True)
            response.raise_for_status()
            path.write_bytes(response.content)
        data_dict[task] = path.read_bytes()
        digest.update(task.encode())
        digest.update(data_dict[task])
    if digest.hexdigest() != config.sha256:
        raise ValueError(f"the files in {folder} have SHA-256 {digest.hexdigest()}")
    return data_dict


# ============= Edits =============


def random_edits(document: ContractDocument, generator: random.Random, count: int) -> list[Edit]:
    """Return edits that do not overlap: words, sentences, whole paragraphs, and new paragraphs."""
    edit_list: list[Edit] = []
    while len(edit_list) < count:
        paragraph = generator.choice(document.paragraphs)
        start, end = paragraph.start, paragraph.end
        kind = generator.choice(["words", "sentence", "paragraph", "insert", "delete", "new"])
        if kind == "new":
            edit_list.append(Edit(start, end, NEW_PARAGRAPH, o_paragraph=True))
            continue
        if kind != "paragraph" and end - start > 12:
            start = generator.randrange(start, end - 4)
            end = min(end, start + generator.choice([1, 3, 9, 40, 160]))
        old = document.text[start:end]
        if kind == "sentence" and ". " in old:
            old = old[: old.index(". ") + 1]
        new = {"insert": f"{old} and more", "delete": ""}.get(kind, generator.choice(NEW_TEXT_LIST))
        edit = Edit(start, start + len(old), new)
        if new != old and not any(edit.overlaps(other) for other in edit_list):
            edit_list.append(edit)
    return edit_list


# ============= Undoing =============


def _joined(child_list: list[tuple]) -> list[tuple]:
    """Join neighbours that a change has cut: texts in a run, and runs of the same look."""
    result: list[tuple] = []
    for child in child_list:
        last = result[-1] if result else None
        if last and child[0] == last[0] == f"{W}t":
            result[-1] = (*last[:3], last[3] + child[3])
        elif last and child[0] == last[0] == f"{W}r" and child[1] == last[1]:
            looks = [[item for item in run[2] if item[0] == f"{W}rPr"] for run in (last, child)]
            if looks[0] == looks[1]:
                content = [item for item in child[2] if item[0] != f"{W}rPr"]
                result[-1] = (*last[:2], tuple(_joined([*last[2], *content])), "")
            else:
                result.append(child)
        else:
            result.append(child)
    return result


def without_changes(
    element: ElementTree.Element,
    change_set: frozenset[str] = frozenset(),
    comment_set: frozenset[str] = frozenset(),
    o_deleted: bool = False,
) -> tuple | None:
    """
    Return an element as nested tuples as if some changes had been rejected.

    Parameters
    ----------
    element : Element
        The element, such as the root of the main part.
    change_set, comment_set : frozenset of str
        Ids of the changes to undo and of the comments to leave out.
    o_deleted : bool
        Whether one of these changes deleted the element.

    Returns
    -------
    tuple or None
        Name, attributes, children, and text; None for what a change added. Runs without content
        are left out as well.
    """
    number = element.get(f"{W}id")
    mark = element.find(f"{W}pPr/{W}rPr/{W}ins") if element.tag == f"{W}p" else None
    o_added = (element.tag == f"{W}ins" and number in change_set) or (
        element.tag in COMMENT_MARK_SET and number in comment_set
    )
    if o_added or (mark is not None and mark.get(f"{W}id") in change_set):
        return None
    child_list = []
    for child in element:
        o_undone = child.tag == f"{W}del" and child.get(f"{W}id") in change_set
        for item in child if o_undone else [child]:
            plain = without_changes(item, change_set, comment_set, o_deleted or o_undone)
            child_list += [plain] if plain is not None else []
    name = f"{W}t" if element.tag == f"{W}delText" and o_deleted else element.tag
    o_look = name in {f"{W}rPr", f"{W}pPr"}
    if (o_look and not child_list) or (
        name == f"{W}r" and all(child[0] == f"{W}rPr" for child in child_list)
    ):
        return None
    attribute_list = sorted(item for item in element.items() if item[0] != SPACE_ATTRIBUTE)
    text = "" if child_list else element.text or ""
    return name, tuple(attribute_list), tuple(_joined(child_list)), text


def is_undone(old_data: bytes, new_data: bytes) -> tuple[bool, bool]:
    """
    Compare a file with its changed version after the new changes are rejected.

    Returns
    -------
    tuple of bool
        Whether the main part is the original again, and whether every other part never changed.
    """
    with zipfile.ZipFile(io.BytesIO(old_data)) as old, zipfile.ZipFile(io.BytesIO(new_data)) as new:
        before, after = (ElementTree.fromstring(file.read(MAIN_PART)) for file in (old, new))
        o_other = all(
            name in new.namelist() and old.read(name) == new.read(name)
            for name in old.namelist()
            if name not in COMMENT_PART_SET | {MAIN_PART}
        ) and set(new.namelist()) - set(old.namelist()) <= {"word/comments.xml"}

    def added_ids(tag_set: set[str]) -> frozenset[str]:
        number_list = [
            {item.get(f"{W}id") or "" for item in root.iter() if item.tag in tag_set}
            for root in (after, before)
        ]
        return frozenset(number_list[0] - number_list[1])

    undone = without_changes(after, added_ids(CHANGE_TAG_SET), added_ids(COMMENT_MARK_SET))
    return undone == without_changes(before), o_other


# ============= Evaluation =============


@dataclass(frozen=True)
class FileResult:
    """What happened to one contract."""

    edits: int
    tracked: int = 0
    commented: int = 0
    o_written: bool = False
    o_foreign_changes: bool = False
    o_undone: bool = False
    o_other_parts_same: bool = False


def check_file(task: str, data: bytes, seed: int, count: int) -> FileResult:
    """Write random edits into a contract and undo them."""
    word = open_word(data)
    edit_list = random_edits(word.document, random.Random(f"{seed}-{task}"), count)
    item_list = [NamedEdit(edit, f"Rule {number}") for number, edit in enumerate(edit_list, 1)]
    try:
        written = write_changes(data, item_list, "Reviewer", MOMENT)
    except (UnwritableError, RuntimeError) as error:
        logger.warning("contract not written", extra={"task": task, "reason": str(error)})
        return FileResult(edits=len(edit_list))
    root = ElementTree.fromstring(word.package.read(MAIN_PART) or b"")
    o_undone, o_same = is_undone(data, written.data)
    return FileResult(
        edits=len(edit_list),
        tracked=written.tracked,
        commented=written.commented,
        o_written=True,
        o_foreign_changes=any(item.tag in CHANGE_TAG_SET for item in root.iter()),
        o_undone=o_undone,
        o_other_parts_same=o_same,
    )


def run_word_eval(config: WordEvalConfig, data_dict: dict[str, bytes]) -> dict:
    """Return the metrics over all contracts."""
    counter: Counter[str] = Counter()
    for task, data in data_dict.items():
        result = check_file(task, data, config.seed, config.edits_per_file)
        counter["contracts"] += 1
        counter["edits"] += result.edits
        counter["tracked"] += result.tracked
        counter["commented"] += result.commented
        counter["written"] += result.o_written
        counter["with_changes_of_others"] += result.o_foreign_changes
        counter["undone_to_the_original"] += result.o_undone
        counter["other_parts_unchanged"] += result.o_other_parts_same
    return {
        "dataset": {"name": config.dataset.name, "license": config.dataset.license},
        "seed": config.seed,
        **counter,
    }


def cli_eval(args) -> int:
    """`meridian eval word`: write, undo, and compare, and write the results file."""
    config_path = args.config or DEFAULT_CONFIG_PATH
    config = load_config(WordEvalConfig, config_path)
    if git_sha().endswith(DIRTY_SUFFIX):
        raise SystemExit("commit the code first, so that the result names the code behind it")
    data_dict = fetch_contracts(config.dataset, args.data_dir or config.dataset.data_dir)
    metrics = run_word_eval(config, data_dict)
    print(json.dumps(metrics, indent=2))
    print(
        write_result(
            config.output,
            metrics,
            config_path,
            notes=(
                "The edits are random, so this measures the writer and not the suggestions. A "
                "change counts as undone when the main part has the same elements, attributes, and "
                "words as the original once it is rejected. The writer itself also checks that the "
                "accepted text is the intended one, and gives no file otherwise."
            ),
        )
    )
    return 0
